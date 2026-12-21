"""Khởi tạo data/listings_master.csv, sync_state.json và dashboard_data.json ban đầu."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

import pandas as pd

CRAWLER_DIR = Path(__file__).resolve().parent
DEMO_ROOT = CRAWLER_DIR.parent
WORKSPACE_ROOT = DEMO_ROOT.parent
PTDL_ROOT = WORKSPACE_ROOT / "PTDL_11-2026"

if str(CRAWLER_DIR) not in sys.path:
    sys.path.insert(0, str(CRAWLER_DIR))

import build_dashboard_data as builder  # noqa: E402
import model_predictor as mp  # noqa: E402
import sync_listings as sl  # noqa: E402


def _extract_existing_demo_entries(html_path: Path) -> dict[int, dict]:
    """Đọc các bản ghi RAW_LISTINGS hiện có trong consultant_dashboard_demo.html."""
    txt = html_path.read_text(encoding="utf-8")
    m = re.search(r"const RAW_LISTINGS = \[(.*?)\];\s*\n", txt, re.S)
    if not m:
        return {}
    block = m.group(1)
    by_id: dict[int, dict] = {}

    # Các dòng JSON chuẩn trên 1 dòng
    for line in block.splitlines():
        s = line.strip().rstrip(",")
        if s.startswith('{"id":'):
            obj = json.loads(s)
            by_id[int(obj["id"])] = obj

    # 25 dòng đầu dạng JS object literal (key không có dấu ngoặc kép)
    pattern = re.compile(
        r"\{ id: (\d+), title: (\"[^\"]*\"), address: (\"[^\"]*\"), "
        r"qh: (\"[^\"]*\"), type: (\"[^\"]*\"), gia: ([^,]+), dt: ([^,]+), "
        r"mt: ([^,]+), dv: ([^,]+), pn: ([^,]+), tang: ([^,]+), "
        r"legal: (\"[^\"]*\"), roadTier: (\"[^\"]*\"), date: (\"[^\"]*\"), "
        r"lat: ([^,]+), lon: ([^,]+), models: (\[[^\]]+\]), coordApprox: (true|false)"
    )
    for match in pattern.finditer(block):
        lid = int(match.group(1))
        obj = {
            "id": lid,
            "title": json.loads(match.group(2)),
            "address": json.loads(match.group(3)),
            "qh": json.loads(match.group(4)),
            "type": json.loads(match.group(5)),
            "gia": float(match.group(6)),
            "dt": float(match.group(7)),
            "mt": None if match.group(8) == "null" else float(match.group(8)),
            "dv": None if match.group(9) == "null" else float(match.group(9)),
            "pn": None if match.group(10) == "null" else int(match.group(10)),
            "tang": None if match.group(11) == "null" else int(match.group(11)),
            "legal": json.loads(match.group(12)),
            "roadTier": json.loads(match.group(13)),
            "date": json.loads(match.group(14)),
            "lat": float(match.group(15)),
            "lon": float(match.group(16)),
            "models": json.loads(match.group(17)),
            "coordApprox": match.group(18) == "true",
        }
        if lid == 45452560:
            # Giữ nguyên clusterGroup cho tin #45452560
            cg_match = re.search(
                r"id: 45452560.*?clusterGroup:\s*(\[.*?\])\s*\},",
                block,
                re.S,
            )
            if cg_match:
                cg_raw = cg_match.group(1)
                cg_json = re.sub(r'(\b(?:id|label|gia|legal|avm|date)\b):', r'"\1":', cg_raw)
                obj["clusterGroup"] = json.loads(cg_json)
        by_id[lid] = obj
    return by_id


def bootstrap() -> None:
    """Tạo dữ liệu ban đầu từ PTDL_11-2026 và consultant_dashboard_demo.html."""
    clean_csv = PTDL_ROOT / "data" / "processed" / "data_clean_notImpute.csv"
    html_src = WORKSPACE_ROOT / "consultant_dashboard_demo.html"

    df = pd.read_csv(clean_csv, encoding="utf-8-sig")
    df["Mã tin"] = df["Mã tin"].astype(int)
    demo_entries = _extract_existing_demo_entries(html_src)
    demo_order = {lid: i for i, lid in enumerate(demo_entries.keys())}

    artifacts = mp.load_artifacts()
    batch_preds = mp.predict_batch(df, artifacts)

    now_iso = datetime.now(timezone.utc).isoformat()
    records = []
    sync_items = {}

    for idx, row in enumerate(df.to_dict(orient="records")):
        lid = int(row["Mã tin"])
        demo = demo_entries.get(lid)
        models_pred = demo["models"] if demo else batch_preds[idx]
        row["models_json"] = json.dumps(models_pred)
        row["road_tier"] = demo["roadTier"] if demo else "Theo khu vực"
        row["coord_approx"] = bool(demo["coordApprox"]) if demo else bool(
            pd.isna(row.get("Latitude")) or float(row.get("Latitude", 0)) > 12
        )
        row["cluster_group_json"] = (
            json.dumps(demo["clusterGroup"], ensure_ascii=False)
            if demo and "clusterGroup" in demo
            else ""
        )
        row["sync_action"] = "seed_test" if demo else "seed"
        row["display_order"] = demo_order.get(lid, 1000 + idx)
        row["active"] = True
        row["updated_at_utc"] = now_iso
        if demo:
            row["Latitude"] = demo["lat"]
            row["Longitude"] = demo["lon"]
        records.append(row)

        sync_items[str(lid)] = {
            "card_hash": "",
            "detail_hash": sl.compute_detail_hash(row),
            "last_seen_at": now_iso,
            "last_verified_at": now_iso,
        }

    master_df = pd.DataFrame(records)
    data_dir = DEMO_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    master_df.to_csv(data_dir / "listings_master.csv", index=False, encoding="utf-8-sig")

    sl.save_sync_state(
        {"items": sync_items, "deleted_history": [], "last_run_utc": now_iso},
        data_dir / "sync_state.json",
    )

    init_status = {
        "last_sync_utc": now_iso,
        "status": "seeded",
        "added": 0,
        "updated": 0,
        "deleted": 0,
        "catalog_seen": 0,
        "verified_checked": 0,
        "active_count": len(master_df),
        "use_runtime_today": False,
        "note": "Khởi tạo từ bộ dữ liệu sạch PTDL_11-2026 (1.839 tin · 24 quận/huyện).",
    }
    (data_dir / "sync_status.json").write_text(
        json.dumps(init_status, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    payload = builder.build_dashboard_json(
        data_dir / "listings_master.csv",
        data_dir / "sync_status.json",
        data_dir / "dashboard_data.json",
    )
    print(
        f"Bootstrapped DEMO-DS111 data: {payload['total_active']} listings, "
        f"demo_matched={sum(1 for lid in master_df['Mã tin'] if lid in demo_entries)}/{len(demo_entries)}, "
        f"json_size={(data_dir / 'dashboard_data.json').stat().st_size / 1024:.1f} KB"
    )


if __name__ == "__main__":
    bootstrap()
