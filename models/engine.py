"""Biến đổi theo fold, mô hình và API suy luận DS111."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.neighbors import BallTree
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import feature_selector as fs
import tail_features as tf
import imputation as imp

ROOT = Path(__file__).resolve().parent
GROUPS = json.loads((ROOT / "groups.json").read_text())
NEW = sum(GROUPS.values(), [])
TEXT = sum(
    [v for k, v in GROUPS.items() if k.startswith(("G4", "G5", "G6"))], []
)
FIELDS = imp.TARGET_IMPUTE_COLS
ID = "Mã tin"
Q = "quan_huyen"
B = "loai_bds"
A = "dien_tich_m2"
Y = "gia_ty"
GPS = ["Latitude", "Longitude"]
BASE = [A, Q, B, "so_tang"]
CATS = [Q, B, "osm_road_tier"]
CORE = list(fs.STRUCT4_LOG_COLS) + ["so_tang", "log_dist_cbd"]
FAMILIES = [
    "Simple Linear Regression",
    "Multiple Linear Regression",
    "Polynomial Ridge",
    "XGBoost",
    "LightGBM",
]


def prepare(d):
    """Chỉ fit trên phần train của fold."""
    return dict(
        imputer=imp.fit_iterative_imputer(d),
        median=d[FIELDS].median(),
        levels={k: sorted(d[k].unique()) for k in CATS},
        geo=tf.SpatialWardEncoder(random_state=42).fit(d, d[Y]),
    )


def features(d, p, method="Iterative", train=False):
    """Tạo FS1–FS4, dùng mã hóa chéo với các biến phụ thuộc giá."""
    z = d.copy()
    if method == "Iterative":
        z = imp.transform_iterative_imputer(z, p["imputer"])
    elif method == "Median":
        z[FIELDS] = z[FIELDS].fillna(p["median"])
    elif method != "NaN":
        raise ValueError(method)
    for k in fs.STRUCT4_LOG_COLS:
        z[k] = np.log1p(z[k])

    def hot(k, prefix, ref):
        return pd.DataFrame(
            {
                prefix + str(v): d[k].eq(v).astype(float)
                for v in p["levels"][k]
                if v != ref
            },
            index=d.index,
        )

    road = hot("osm_road_tier", "osm_road_", fs.ROAD_REF_CATEGORY[9:])
    qh = hot(Q, "qh_", p["levels"][Q][0])
    one = pd.concat([z[fs.get_selected_columns("v2_no_wc")], road], axis=1)
    two = pd.concat([one, qh], axis=1)
    three = pd.concat([two, z[fs.WC_FEATURES + tf.EXTRA_SPATIAL_COLS]], axis=1)
    sets = {"FS1": one, "FS2": two, "FS3": three}
    if method == "Iterative":
        geo = (
            tf._compute_inner_oof(d, d[Y], n_inner=5)
            if train
            else p["geo"].transform(d)
        )
        sets["FS4"] = pd.concat([three, d[TEXT], geo], axis=1)
    for k, x in sets.items():
        assert not x.columns.duplicated().any() and Y not in x
        sets[k] = x.astype(float)
        if method != "NaN":
            valid = np.isfinite(sets[k].to_numpy())
            if not valid.all():
                bad = sets[k].columns[~valid.all(axis=0)].tolist()
                raise ValueError(f'{k} còn NaN hoặc vô cực ở các cột {bad}')
    return sets


def fit_model(kind, x, y, degree=2):
    """Fit hồi quy, chọn biến đơn theo tương quan tuyệt đối trên train."""
    y = np.asarray(y, float)
    is_tweedie = kind.endswith("Tweedie")
    z = y if is_tweedie else np.log1p(y)
    if kind == "Simple":
        arr = x.to_numpy()
        centered = arr - arr.mean(axis=0)
        scores = np.abs(centered.T @ (z - z.mean())) / np.maximum(
            np.linalg.norm(centered, axis=0), 1e-10
        )
        x = x.iloc[:, [scores.argmax()]]
    if kind in ("Simple", "OLS"):
        model = LinearRegression()
    elif kind == "Poly":
        poly = make_pipeline(
            StandardScaler(), PolynomialFeatures(degree, include_bias=False)
        )
        model = make_pipeline(
            ColumnTransformer([("core", poly, CORE)], remainder="passthrough"),
            StandardScaler(),
            Ridge(alpha=50),
        )
    elif kind in ("LGBM", "LGBM_Tweedie"):
        args = (
            dict(
                objective="tweedie",
                tweedie_variance_power=1.5,
                n_estimators=400,
            )
            if is_tweedie
            else dict(objective="regression", n_estimators=350)
        )
        model = LGBMRegressor(
            **args,
            num_leaves=31,
            learning_rate=0.03,
            min_child_samples=10,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=2.0,
            n_jobs=2,
            random_state=42,
            verbosity=-1,
        )
    else:
        assert kind in ("XGB", "XGB_Tweedie")
        args = (
            dict(objective="reg:tweedie", tweedie_variance_power=1.5)
            if is_tweedie
            else dict(objective="reg:squarederror")
        )
        model = XGBRegressor(
            **args,
            n_estimators=400,
            learning_rate=0.04,
            max_depth=4,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=3.0,
            random_state=42,
            n_jobs=2,
            tree_method="hist",
        )
    model.fit(x, z)
    return kind, list(x), model


def infer(bundle, x):
    """Quy đổi về tỷ đồng."""
    kind, cols, m = bundle
    pred = np.asarray(m.predict(x[cols]), float)
    return np.maximum(
        0,
        pred if kind.endswith("Tweedie") else np.expm1(np.clip(pred, -20, 20)),
    )


def reference(d):
    """Chỉ lưu các thông tin dùng để điền input."""
    gis = list(
        dict.fromkeys(
            tf.EXTRA_SPATIAL_COLS
            + [
                "log_dist_cbd",
                "dist_chronic_flood_m",
                "flood_score_1km",
                "dist_water_m",
                "elevation_m",
                "dist_major_road_m",
            ]
        )
    )
    keys = [Q, B, "osm_road_tier"]
    num = (
        gis
        + ["loai_tin_ord", "co_via_he", "hem_xe_hoi"]
        + [c for c in fs.COMMON_OHE_FEATURES if not c.startswith("loai_bds_")]
    )
    return dict(
        gis=gis,
        stats=d.groupby([Q, B])[num].median(),
        default=d[num].median(),
        modes=d[keys].mode().iloc[0],
        roads=d.groupby(Q).osm_road_tier.agg(lambda x: x.mode()[0]),
        tree=BallTree(np.radians(d[GPS].values), metric="haversine"),
        near=d[gis + ["osm_road_tier"]].reset_index(drop=True),
    )


def expand(u, r):
    """Mở rộng dữ liệu form theo phân khúc và GPS gần nhất."""
    u = u.copy()
    u[Q] = u[Q].fillna(r["modes"][Q]) if Q in u else r["modes"][Q]
    u[B] = u[B].fillna(r["modes"][B]) if B in u else r["modes"][B]
    d = (
        r["stats"]
        .reindex(pd.MultiIndex.from_frame(u[[Q, B]]))
        .reset_index(drop=True)
        .fillna(r["default"])
    )
    d.index = u.index
    d["osm_road_tier"] = (
        u[Q].map(r["roads"]).fillna(r["modes"]["osm_road_tier"])
    )
    if set(GPS) <= set(u):
        near = (
            r["tree"]
            .query(np.radians(u[GPS].values), k=1, return_distance=False)
            .ravel()
        )
        for k in r["near"]:
            d[k] = r["near"][k].iloc[near].values
    for k in [A, Q, B, *FIELDS, *GPS, "Địa chỉ", "Tiêu đề", "Mô tả"]:
        if k in u:
            d[k] = u[k]
        elif k not in d:
            d[k] = np.nan if k in FIELDS else ""
    for k in imp.BDS_OHE_COLS:
        d[k] = d[B].eq(k[9:]).astype(float)
    for k in FIELDS:
        d[k] = d[k].astype(float)
        d[k + "_missing"] = d[k].isna().astype(float)
    return pd.concat([d, tf.extract_luxury_text_features(d)], axis=1)
