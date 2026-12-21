"""Đặc trưng cấu trúc siêu sang và cụm không gian OOF chống rò rỉ."""

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.neighbors import BallTree

EARTH_RADIUS_KM = 6371.0088
EXTRA_SPATIAL_COLS = [
    "Latitude",
    "Longitude",
    "dist_metro_km",
    "metro_proximity_2km",
    "dist_cbd_road_km",
    "duration_cbd_min",
    "dist_bus_m",
    "bus_stops_500m",
    "dist_heritage_km",
    "heritage_count_1km",
]

_PRICE_LEAK_RE = re.compile(
    r"(?:giá(?:\s*bán)?\s*[:\-]?\s*|chỉ\s+)?\d+(?:[.,]\d+)?\s*"
    r"(?:tỷ|tỉ|ty\b|tr(?:iệu)?\s*/\s*m2?)",
    flags=re.IGNORECASE,
)
_THOUSAND_DOT_RE = re.compile(r"^\d{1,3}(?:[.,]\d{3})+$")
_HAM_CNT_RE = re.compile(r"(\d+)\s*(?:tầng\s+)?hầm\b", re.I)
_HAM_ANY_RE = re.compile(r"\b(?:\d+\s*)?(?:tầng\s+)?hầm\b", re.I)
_ELEVATOR_RE = re.compile(r"thang\s*máy", re.I)
_CORNER_RE = re.compile(
    r"(?:[23]\s*mặt\s*tiền|[23]mt\b|lô\s*góc|căn\s*góc)", re.I
)
_COMPOUND_LUX_RE = re.compile(
    r"(?:compound|biệt\s*lập|đơn\s*lập|dinh\s*thự|ven\s*sông|"
    r"view\s*sông|bến\s*du\s*thuyền|penthouse|villa|sân\s*vườn)",
    re.I,
)
_BUILDING_KW_RE = re.compile(
    r"(?:tòa\s*nhà|building|văn\s*phòng|chdv|căn\s*hộ\s*dịch\s*vụ|"
    r"khách\s*sạn|ctxd)",
    re.I,
)
_PARTIAL_TC_RE = re.compile(
    r"(?:\btc\s*\d+|thổ\s*cư\s*\d+|đất\s*vườn|chưa\s*lên\s*thổ)", re.I
)
_DTSD_RE = re.compile(
    r"(?:dtsd|dt\s*sàn|diện\s*tích\s*sàn(?:\s*sử\s*dụng)?|"
    r"tổng\s*dts(?:d)?|sàn\s*xd)[^\d]{0,15}(\d+(?:[.,]\d+)?)\s*m",
    re.I,
)
_HDT_ANY_RE = re.compile(
    r"(?:hđt|hợp\s*đồng\s*thuê|cho\s*thuê\s*\d+|đang\s*thuê|"
    r"thu\s*nhập\s*\d+)",
    re.I,
)
_HDT_VAL_RE = re.compile(
    r"(?:hđt|hợp\s*đồng\s*thuê|cho\s*thuê|thu\s*nhập)"
    r"[^\d]{0,20}(\d+(?:[.,]\d+)?)\s*(?:tr|triệu)"
    r"(?:\s*/\s*th(?:áng)?|\s*tháng)?",
    re.I,
)
_WARD_RE = re.compile(r"(Phường|Xã|Thị\s*trấn)\s+([^,]+)", flags=re.IGNORECASE)


def _mask_sale_prices(text):
    """Che cụm giá bán (tỷ, tr/m2) trước khi trích xuất văn bản."""
    return _PRICE_LEAK_RE.sub(" <PRICE_MASKED> ", text)


def _parse_vn_number(raw_str):
    """Chuẩn hóa số kiểu Việt Nam (1.043 -> 1043, 321,6 -> 321.6)."""
    s = str(raw_str).strip()
    if _THOUSAND_DOT_RE.match(s):
        return float(s.replace(".", "").replace(",", ""))
    if "," in s and "." in s:
        return float(s.replace(".", "").replace(",", "."))
    return float(s.replace(",", "."))


def _extract_first_num(pattern, text, lo, hi):
    """Trích số thực đầu tiên khớp pattern trong ngưỡng hợp lệ."""
    m = pattern.search(text)
    if not m:
        return np.nan
    try:
        val = _parse_vn_number(m.group(1))
    except ValueError:
        return np.nan
    return val if lo <= val <= hi else np.nan


def parse_sub_district(df):
    """Tách tiểu vùng Thủ Đức (Q2/Q9/Thủ Đức cũ) từ Địa chỉ."""
    addrs = df["Địa chỉ"].fillna("").astype(str).str.lower()
    qhs = df["quan_huyen"].fillna("Khac").astype(str)
    out = qhs.copy()
    is_td = qhs == "Thành phố Thủ Đức"
    for tag, kw in [
        ("ThuDuc_Quan2", "quận 2"),
        ("ThuDuc_Quan9", "quận 9"),
        ("ThuDuc_Cu", "thủ đức"),
    ]:
        mask = is_td & addrs.str.contains(kw, regex=False)
        out = np.where(mask, tag, out)
    return pd.Series(out, index=df.index, name="sub_district")


def parse_ward_keys(df):
    """Tạo khóa Quận/Tiểu vùng + Phường tránh trùng tên Phường 11/12."""
    sub_dist = parse_sub_district(df)
    wards = []
    for addr in df["Địa chỉ"].fillna("").astype(str):
        m = _WARD_RE.search(addr)
        w = f"{m.group(1).title()} {m.group(2).strip()}" if m else "Khac"
        wards.append(w)
    return pd.Series(
        [f"{sd} | {w}" for sd, w in zip(sub_dist, wards)],
        index=df.index,
        name="ward_key",
    )


def extract_luxury_text_features(df):
    """Trích đặc trưng cấu trúc, DTSD và dòng tiền thuê sạch rò rỉ."""
    raw_txt = (
        df["Tiêu đề"].fillna("").astype(str)
        + " "
        + df["Mô tả"].fillna("").astype(str)
    ).str.replace("\n", " ", regex=False)
    clean_txt = raw_txt.map(_mask_sale_prices)
    area = df["dien_tich_m2"].astype(float).clip(lower=1.0)

    so_ham_vals = []
    dtsd_vals = []
    hdt_vals = []
    for txt in clean_txt:
        m_ham = _HAM_CNT_RE.search(txt)
        if m_ham and 1 <= int(m_ham.group(1)) <= 4:
            so_ham_vals.append(float(m_ham.group(1)))
        elif _HAM_ANY_RE.search(txt):
            so_ham_vals.append(1.0)
        else:
            so_ham_vals.append(0.0)

        dtsd_vals.append(_extract_first_num(_DTSD_RE, txt, 15.0, 15000.0))
        hdt_vals.append(_extract_first_num(_HDT_VAL_RE, txt, 1.0, 2000.0))

    dtsd_s = pd.Series(dtsd_vals, index=df.index, dtype=float)
    hdt_s = pd.Series(hdt_vals, index=df.index, dtype=float)
    far = (dtsd_s / area).clip(lower=0.3, upper=15.0)

    feats = pd.DataFrame(
        {
            "has_basement": (np.array(so_ham_vals) > 0).astype(float),
            "so_ham": np.array(so_ham_vals, dtype=float),
            "has_elevator": clean_txt.str.contains(_ELEVATOR_RE).astype(float),
            "is_corner_2mt": clean_txt.str.contains(_CORNER_RE).astype(float),
            "has_compound_luxury": clean_txt.str.contains(
                _COMPOUND_LUX_RE
            ).astype(float),
            "has_building_kw": clean_txt.str.contains(_BUILDING_KW_RE).astype(
                float
            ),
            "has_partial_thocu": clean_txt.str.contains(_PARTIAL_TC_RE).astype(
                float
            ),
            "dtsd_missing": dtsd_s.isna().astype(float),
            "log_dtsd_m2": np.log1p(dtsd_s.fillna(0.0)),
            "log_floor_area_ratio": np.log1p(far.fillna(0.0)),
            "has_hdt": (
                clean_txt.str.contains(_HDT_ANY_RE) | hdt_s.notna()
            ).astype(float),
            "hdt_missing": hdt_s.isna().astype(float),
            "log_hdt_trieu_thang": np.log1p(hdt_s.fillna(0.0)),
        },
        index=df.index,
    )
    return feats


class SpatialWardEncoder(BaseEstimator, TransformerMixin):
    """Mã hóa In-District Spatial KMeans, Ward TE và Haversine KNN."""

    def __init__(
        self,
        k_short=5,
        k_wide=15,
        min_cluster_split=60,
        smooth_cluster=8.0,
        smooth_ward=5.0,
        min_dist_km=0.08,
        random_state=42,
    ):
        self.k_short = k_short
        self.k_wide = k_wide
        self.min_cluster_split = min_cluster_split
        self.smooth_cluster = smooth_cluster
        self.smooth_ward = smooth_ward
        self.min_dist_km = min_dist_km
        self.random_state = random_state

    @staticmethod
    def _coords_km(df):
        """Đổi Latitude/Longitude sang tọa độ xấp xỉ km tại TP.HCM."""
        return np.column_stack(
            [
                df["Latitude"].astype(float) * 111.0,
                df["Longitude"].astype(float) * 109.0,
            ]
        )

    @staticmethod
    def _coords_rad(df):
        """Đổi Latitude/Longitude sang radian cho Haversine BallTree."""
        return np.radians(
            df[["Latitude", "Longitude"]].astype(float).to_numpy()
        )

    @staticmethod
    def _smoothed_map(keys, vals, parent_vals, m):
        """Tính Target Encoding có Bayesian smoothing về nhóm cha."""
        tmp = pd.DataFrame({"k": keys, "v": vals, "p": parent_vals})
        grp = tmp.groupby("k").agg(
            n=("v", "count"), s=("v", "sum"), p=("p", "mean")
        )
        return ((grp["s"] + m * grp["p"]) / (grp["n"] + m)).to_dict()

    def _assign_dcl(self, df):
        """Gán nhãn tiểu cụm tọa độ theo từng quận/huyện."""
        coords_km = self._coords_km(df)
        qhs = df["quan_huyen"].fillna("Khac").astype(str).tolist()
        out = []
        for idx, qh in enumerate(qhs):
            km = self.sub_kmeans_.get(qh)
            if km is None:
                out.append(f"{qh}__C0")
            else:
                lbl = int(km.predict(coords_km[idx : idx + 1])[0])
                out.append(f"{qh}__C{lbl}")
        return pd.Series(out, index=df.index)

    def _idw_knn(self, tree, coords_rad, ref_vals, k):
        """Truy vấn K láng giềng gần nhất và tính trung bình IDW."""
        k_eff = min(k, len(ref_vals))
        dist_rad, idxs = tree.query(coords_rad, k=k_eff)
        dist_km = dist_rad * EARTH_RADIUS_KM
        w = 1.0 / (dist_km + self.min_dist_km)
        w = w / np.sum(w, axis=1, keepdims=True)
        vals = np.sum(w * ref_vals[idxs], axis=1)
        return vals, dist_km[:, 0]

    def fit(self, df_train, y_raw):
        """Học các tâm cụm theo quận, bảng TE và BallTree trên Train."""
        y_arr = np.asarray(y_raw, dtype=float)
        raw_area = df_train["dien_tich_m2"].astype(float).to_numpy()
        area = np.clip(raw_area, 1.0, None)
        self.tr_log_pm2_ = np.log(np.clip(y_arr * 1000.0 / area, 1.0, None))
        self.tr_log1p_y_ = np.log1p(y_arr)
        self.global_log_pm2_ = float(np.mean(self.tr_log_pm2_))

        # 1. Phân cụm In-District Spatial KMeans
        self.sub_kmeans_ = {}
        coords_km = self._coords_km(df_train)
        qhs = df_train["quan_huyen"].fillna("Khac").astype(str)
        for qh, grp_idx in qhs.groupby(qhs).groups.items():
            pos = df_train.index.get_indexer(grp_idx)
            n = len(pos)
            if n >= self.min_cluster_split:
                k = int(np.clip(round(n / 65.0), 2, 6))
                km = KMeans(
                    n_clusters=k,
                    random_state=self.random_state,
                    n_init=10,
                ).fit(coords_km[pos])
                self.sub_kmeans_[qh] = km
            else:
                self.sub_kmeans_[qh] = None

        dcl = self._assign_dcl(df_train)
        subdist = parse_sub_district(df_train)
        ward = parse_ward_keys(df_train)

        # 2. Target Encoding phân cấp (Global -> Quận -> Cụm -> Phường)
        parent_global = np.full(len(df_train), self.global_log_pm2_)
        self.qh_te_ = self._smoothed_map(
            qhs, self.tr_log_pm2_, parent_global, self.smooth_cluster
        )
        qh_prior = qhs.map(self.qh_te_).fillna(self.global_log_pm2_).to_numpy()
        self.subdist_te_ = self._smoothed_map(
            subdist, self.tr_log_pm2_, qh_prior, self.smooth_cluster
        )
        sub_prior = subdist.map(self.subdist_te_).fillna(self.global_log_pm2_)
        self.ward_te_ = self._smoothed_map(
            ward, self.tr_log_pm2_, sub_prior.to_numpy(), self.smooth_ward
        )
        self.dcl_te_ = self._smoothed_map(
            dcl, self.tr_log_pm2_, qh_prior, self.smooth_cluster
        )

        dcl_vals = pd.Series(list(self.dcl_te_.values()))
        self.tier_edges_ = np.quantile(dcl_vals, [0.2, 0.4, 0.6, 0.8])

        # Chọn top 20% cụm có >= 15 mẫu làm tâm cụm siêu sang
        tr_rad = self._coords_rad(df_train)
        cl_df = pd.DataFrame(
            {
                "dcl": dcl.values,
                "lat": tr_rad[:, 0],
                "lon": tr_rad[:, 1],
            }
        )
        cl_cnt = cl_df.groupby("dcl").agg(
            n=("lat", "count"), lat=("lat", "mean"), lon=("lon", "mean")
        )
        cl_cnt["te"] = cl_cnt.index.map(self.dcl_te_)
        elig = cl_cnt[cl_cnt["n"] >= 15].sort_values("te", ascending=False)
        n_top = max(3, int(np.ceil(0.2 * len(elig))))
        wealth_centers = elig.head(n_top)[["lat", "lon"]].to_numpy()
        self.wealth_tree_ = BallTree(wealth_centers, metric="haversine")

        # 3. BallTree toàn cục và theo từng loại BĐS
        self.tree_all_ = BallTree(tr_rad, metric="haversine")
        self.type_trees_ = {}
        self.type_vals_ = {}
        for bds_type, grp_idx in df_train.groupby("loai_bds").groups.items():
            pos = df_train.index.get_indexer(grp_idx)
            if len(pos) >= 5:
                self.type_trees_[bds_type] = BallTree(
                    tr_rad[pos], metric="haversine"
                )
                self.type_vals_[bds_type] = self.tr_log_pm2_[pos]
        return self

    def transform(self, df_query):
        """Biến đổi tập truy vấn độc lập sang các đặc trưng không gian OOF."""
        q_rad = self._coords_rad(df_query)
        qhs = df_query["quan_huyen"].fillna("Khac").astype(str)
        subdist = parse_sub_district(df_query)
        ward = parse_ward_keys(df_query)
        dcl = self._assign_dcl(df_query)

        qh_est = qhs.map(self.qh_te_).fillna(self.global_log_pm2_)
        sub_est = subdist.map(self.subdist_te_).fillna(qh_est)
        ward_est = ward.map(self.ward_te_).fillna(sub_est)
        dcl_est = dcl.map(self.dcl_te_).fillna(qh_est)
        dcl_tier = (np.digitize(dcl_est, self.tier_edges_) + 1).astype(float)

        w_dist_rad, _ = self.wealth_tree_.query(q_rad, k=1)
        dist_wealth_km = w_dist_rad[:, 0] * EARTH_RADIUS_KM

        knn5_pm2, knn1_dist = self._idw_knn(
            self.tree_all_, q_rad, self.tr_log_pm2_, self.k_short
        )
        knn15_pm2, _ = self._idw_knn(
            self.tree_all_, q_rad, self.tr_log_pm2_, self.k_wide
        )
        knn5_y, _ = self._idw_knn(
            self.tree_all_, q_rad, self.tr_log1p_y_, self.k_short
        )

        same_type_pm2 = knn5_pm2.copy()
        for bds_type, grp_idx in df_query.groupby("loai_bds").groups.items():
            if bds_type in self.type_trees_:
                pos = df_query.index.get_indexer(grp_idx)
                vals, _ = self._idw_knn(
                    self.type_trees_[bds_type],
                    q_rad[pos],
                    self.type_vals_[bds_type],
                    self.k_short,
                )
                same_type_pm2[pos] = vals

        return pd.DataFrame(
            {
                "oof_dcl_te_log_pm2": dcl_est.to_numpy(dtype=float),
                "oof_dcl_tier": dcl_tier,
                "oof_dist_wealth_cluster_km": np.log1p(dist_wealth_km),
                "oof_subdist_te_log_pm2": sub_est.to_numpy(dtype=float),
                "oof_ward_te_log_pm2": ward_est.to_numpy(dtype=float),
                "oof_knn5_log_pm2": knn5_pm2,
                "oof_knn15_log_pm2": knn15_pm2,
                "oof_knn5_log1p_price": knn5_y,
                "oof_knn5_same_type_log_pm2": same_type_pm2,
                "oof_knn1_dist_km": np.log1p(knn1_dist),
            },
            index=df_query.index,
        )


def _compute_inner_oof(tr_sub_df, y_sub_raw, n_inner=4, random_state=42):
    """Tính OOF nội bộ trong tập con Train để chống rò rỉ lồng nhau."""
    inner_cv = KFold(n_splits=n_inner, shuffle=True, random_state=random_state)
    parts = []
    for in_tr, in_val in inner_cv.split(tr_sub_df):
        enc = SpatialWardEncoder(random_state=random_state)
        enc.fit(tr_sub_df.iloc[in_tr], y_sub_raw.iloc[in_tr])
        parts.append(enc.transform(tr_sub_df.iloc[in_val]))
    return pd.concat(parts, axis=0).reindex(tr_sub_df.index)
