"""Xây dựng data/dashboard_data.json từ listings_master.csv cho GitHub Pages."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
MASTER_PATH = DATA_DIR / "listings_master.csv"
SYNC_STATUS_PATH = DATA_DIR / "sync_status.json"
DASHBOARD_JSON_PATH = DATA_DIR / "dashboard_data.json"

BDS_TYPES = (
    "Tất cả",
    "Nhà riêng",
    "Nhà mặt phố",
    "Biệt thự liền kề",
    "Shophouse",
)
CORE_QHS = (
    "Huyện Bình Chánh",
    "Huyện Cần Giờ",
    "Huyện Củ Chi",
    "Huyện Hóc Môn",
    "Huyện Nhà Bè",
    "Quận 1",
    "Quận 10",
    "Quận 11",
    "Quận 12",
    "Quận 2",
    "Quận 3",
    "Quận 4",
    "Quận 5",
    "Quận 6",
    "Quận 7",
    "Quận 8",
    "Quận 9",
    "Quận Bình Thạnh",
    "Quận Bình Tân",
    "Quận Gò Vấp",
    "Quận Phú Nhuận",
    "Quận Thủ Đức",
    "Quận Tân Bình",
    "Quận Tân Phú",
)


def _safe_float(val: Any, digits: Optional[int] = None) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    if not np.isfinite(f):
        return None
    return round(f, digits) if digits is not None else f


def _safe_int(val: Any) -> Optional[int]:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    if not np.isfinite(f):
        return None
    return int(round(f))


def _compute_segment_stats(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}
    work = df.copy()
    work["don_gia"] = (work["gia_ty"] * 1000.0) / work["dien_tich_m2"]

    for btype in BDS_TYPES:
        sub = work if btype == "Tất cả" else work[work["loai_bds"] == btype]
        if sub.empty:
            stats[btype] = {
                "count": 0,
                "median_gia": 0.0,
                "q1_gia": 0.0,
                "q3_gia": 0.0,
                "median_dg": 0.0,
                "q1_dg": 0.0,
                "q3_dg": 0.0,
                "median_dt": 0.0,
                "pct_le_20": 0.0,
                "pct_gt_100": 0.0,
            }
            continue
        stats[btype] = {
            "count": int(len(sub)),
            "median_gia": round(float(sub["gia_ty"].median()), 2),
            "q1_gia": round(float(sub["gia_ty"].quantile(0.25)), 2),
            "q3_gia": round(float(sub["gia_ty"].quantile(0.75)), 2),
            "median_dg": round(float(sub["don_gia"].median()), 1),
            "q1_dg": round(float(sub["don_gia"].quantile(0.25)), 1),
            "q3_dg": round(float(sub["don_gia"].quantile(0.75)), 1),
            "median_dt": round(float(sub["dien_tich_m2"].median()), 1),
            "pct_le_20": round(float((sub["gia_ty"] <= 20).mean() * 100), 1),
            "pct_gt_100": round(float((sub["gia_ty"] > 100).mean() * 100), 1),
        }
    return stats


def _build_compact(df: pd.DataFrame) -> Dict[str, Any]:
    qhs = sorted(set(CORE_QHS) | set(df["quan_huyen"].dropna().astype(str)))
    types = ["Nhà riêng", "Nhà mặt phố", "Biệt thự liền kề", "Shophouse"]
    qh_idx = {q: i for i, q in enumerate(qhs)}
    t_idx = {t: i for i, t in enumerate(types)}

    rows: List[List[Any]] = []
    for r in df.itertuples(index=False):
        q_i = qh_idx.get(str(r.quan_huyen))
        t_i = t_idx.get(str(r.loai_bds))
        if q_i is None or t_i is None:
            continue
        is_so = 1 if str(r.phap_ly_nhom) == "Sổ đỏ/Sổ hồng" else 0
        rows.append(
            [
                q_i,
                t_i,
                round(float(r.gia_ty), 2),
                round(float(r.dien_tich_m2), 2),
                is_so,
            ]
        )
    return {"qhs": qhs, "types": types, "rows": rows}


def _parse_models(val: Any) -> List[float]:
    if isinstance(val, list):
        return [round(float(x), 2) for x in val]
    if isinstance(val, str) and val.strip():
        arr = json.loads(val)
        return [round(float(x), 2) for x in arr]
    return [0.0, 0.0, 0.0, 0.0, 0.0]


def _parse_optional_json(val: Any) -> Any:
    if isinstance(val, str) and val.strip():
        return json.loads(val)
    return None


def build_dashboard_json(
    master_path: Path = MASTER_PATH,
    sync_status_path: Path = SYNC_STATUS_PATH,
    out_path: Path = DASHBOARD_JSON_PATH,
) -> Dict[str, Any]:
    """Đọc listings_master.csv và xuất dashboard_data.json chuẩn sạch NaN."""
    df = pd.read_csv(master_path, encoding="utf-8-sig")
    if "active" in df.columns:
        df = df[df["active"].astype(bool)].copy()

    df = df.dropna(subset=["Mã tin", "gia_ty", "dien_tich_m2", "quan_huyen", "loai_bds"]).copy()
    df = df[(df["gia_ty"] > 0) & (df["dien_tich_m2"] > 0)].copy()

    # Sắp xếp ưu tiên tin mới cập nhật/thêm mới lên đầu, sau đó ưu tiên mẫu kiểm định, cuối cùng theo ngày đăng
    if "display_order" not in df.columns:
        df["display_order"] = 999999
    if "ngay_dang" not in df.columns:
        df["ngay_dang"] = ""
    df["sort_sync"] = df.get("sync_action", "seed").map(
        {"inserted": 0, "updated": 1, "seed_test": 2, "seed": 3}
    ).fillna(3)
    df = df.sort_values(
        by=["sort_sync", "display_order", "ngay_dang", "Mã tin"],
        ascending=[True, True, False, False],
    ).reset_index(drop=True)

    active_ids = set(df["Mã tin"].astype(int).tolist())
    raw_listings: List[Dict[str, Any]] = []

    for row in df.to_dict(orient="records"):
        item: Dict[str, Any] = {
            "id": int(row["Mã tin"]),
            "title": str(row.get("Tiêu đề") or ""),
            "address": str(row.get("Địa chỉ") or ""),
            "qh": str(row["quan_huyen"]),
            "type": str(row["loai_bds"]),
            "gia": _safe_float(row["gia_ty"], 2),
            "dt": _safe_float(row["dien_tich_m2"], 2),
            "mt": _safe_float(row.get("mat_tien_m"), 2),
            "dv": _safe_float(row.get("duong_vao_m"), 2),
            "pn": _safe_int(row.get("so_phong_ngu")),
            "tang": _safe_int(row.get("so_tang")),
            "legal": str(row.get("phap_ly_nhom") or "Chưa rõ"),
            "roadTier": str(row.get("road_tier") or "Theo khu vực"),
            "date": str(row.get("ngay_dang") or "")[:10],
            "lat": _safe_float(row.get("Latitude"), 5),
            "lon": _safe_float(row.get("Longitude"), 5),
            "models": _parse_models(row.get("models_json")),
            "coordApprox": bool(row.get("coord_approx", False)),
        }
        url_val = row.get("Link")
        if isinstance(url_val, str) and url_val.strip():
            item["url"] = url_val.strip()
        cg = _parse_optional_json(row.get("cluster_group_json"))
        if isinstance(cg, list) and cg:
            filtered_cg = [c for c in cg if int(c["id"]) in active_ids]
            if filtered_cg:
                item["clusterGroup"] = filtered_cg
        raw_listings.append(item)

    sync_meta: Dict[str, Any] = {}
    if sync_status_path.exists():
        sync_meta = json.loads(sync_status_path.read_text(encoding="utf-8"))

    valid_dates = [d for d in df["ngay_dang"].astype(str) if len(d) >= 10 and d[:4].isdigit()]
    today_iso = (
        datetime.now(timezone.utc).strftime("%Y-%m-%dT00:00:00Z")
        if sync_meta.get("use_runtime_today")
        else (max(valid_dates)[:10] + "T00:00:00Z" if valid_dates else "2026-12-18T00:00:00Z")
    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "today_ref": today_iso,
        "total_active": len(raw_listings),
        "district_count": int(df["quan_huyen"].nunique()),
        "date_min": min(valid_dates)[:10] if valid_dates else "",
        "date_max": max(valid_dates)[:10] if valid_dates else "",
        "segment_stats": _compute_segment_stats(df),
        "compact": _build_compact(df),
        "raw_listings": raw_listings,
        "sync_meta": sync_meta,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    res = build_dashboard_json()
    print(
        f"Built dashboard_data.json: {res['total_active']} listings across "
        f"{res['district_count']} districts"
    )
