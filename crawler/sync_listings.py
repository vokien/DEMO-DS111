"""Đồng bộ dữ liệu bất động sản theo chu kỳ 24h: INSERT / UPDATE / DELETE."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CRAWLER_DIR = Path(__file__).resolve().parent
REPO_ROOT = CRAWLER_DIR.parent
if str(CRAWLER_DIR) not in sys.path:
    sys.path.insert(0, str(CRAWLER_DIR))

import build_dashboard_data as builder  # noqa: E402
import model_predictor as mp  # noqa: E402
import preprocessing as pp  # noqa: E402
import scrapling_crawler as sc  # noqa: E402

DATA_DIR = REPO_ROOT / "data"
MASTER_PATH = DATA_DIR / "listings_master.csv"
SYNC_STATE_PATH = DATA_DIR / "sync_state.json"
SYNC_STATUS_PATH = DATA_DIR / "sync_status.json"
DASHBOARD_JSON_PATH = DATA_DIR / "dashboard_data.json"

CORE_DETAIL_FIELDS = (
    "Tiêu đề",
    "Địa chỉ",
    "Khoảng giá",
    "Diện tích",
    "Mặt tiền",
    "Đường vào",
    "Số phòng ngủ",
    "Số phòng tắm, vệ sinh",
    "Số tầng",
    "Pháp lý",
    "Nội thất",
    "Ngày đăng",
    "Ngày hết hạn",
    "Mô tả",
)


def compute_detail_hash(record: Dict[str, Any]) -> str:
    """Băm các trường nội dung chính để phát hiện tin có cập nhật hay không."""
    return sc.compute_fields_hash([record.get(k) for k in CORE_DETAIL_FIELDS])


def load_sync_state(path: Path = SYNC_STATE_PATH) -> Dict[str, Any]:
    """Nạp sổ theo dõi trạng thái từng mã tin."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"items": {}, "deleted_history": [], "last_run_utc": None}


def save_sync_state(state: Dict[str, Any], path: Path = SYNC_STATE_PATH) -> None:
    """Ghi sổ theo dõi trạng thái nguyên tử."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _preprocess_details_row(
    details: Dict[str, Any], valid_qhs: set, valid_types: set
) -> Optional[pd.DataFrame]:
    """Chuẩn hóa 1 bản ghi thô mới cào theo đúng pipeline preprocessing.py."""
    df_raw = pd.DataFrame([details])
    df1 = pp.tien_xu_ly_buoc_1(df_raw)
    if df1.empty:
        return None
    df2 = pp.tien_xu_ly_buoc_2(df1)
    if df2.empty:
        return None
    df3 = pp.khoi_phuc_missing_tu_van_ban(df2)
    df4 = pp.tao_co_missing_va_encode(df3)

    row = df4.iloc[0]
    if str(row["quan_huyen"]) not in valid_qhs:
        return None
    if str(row["loai_bds"]) not in valid_types:
        return None
    if pd.isna(row["gia_ty"]) or float(row["gia_ty"]) <= 0:
        return None
    if pd.isna(row["dien_tich_m2"]) or float(row["dien_tich_m2"]) <= 0:
        return None
    return df4


def _format_master_row(
    df_clean: pd.DataFrame,
    models_pred: List[float],
    sync_action: str,
    now_iso: str,
    existing_order: int = 0,
) -> Dict[str, Any]:
    """Chuyển dòng đã tiền xử lý + dự đoán 5 mô hình thành bản ghi chuẩn master."""
    r = df_clean.iloc[0].to_dict()
    for dcol in ("ngay_dang", "ngay_het_han"):
        val = r.get(dcol)
        if pd.notna(val):
            r[dcol] = pd.Timestamp(val).strftime("%Y-%m-%d")
        else:
            r[dcol] = ""
    lat_ok = pd.notna(r.get("Latitude")) and 9.5 <= float(r["Latitude"]) <= 11.6
    r["coord_approx"] = not lat_ok
    r["road_tier"] = "Theo khu vực"
    r["models_json"] = json.dumps(models_pred)
    r["sync_action"] = sync_action
    r["display_order"] = existing_order
    r["active"] = True
    r["updated_at_utc"] = now_iso
    return r


def _select_verify_candidates(
    master_df: pd.DataFrame,
    state: Dict[str, Any],
    seen_in_catalog: set,
    verify_limit: int,
    today_str: str,
) -> List[Tuple[int, str]]:
    """Chọn danh sách ID/URL ưu tiên kiểm tra tồn tại (hết hạn trước, lâu check sau)."""
    if verify_limit == 0 or master_df.empty:
        return []
    items_state = state.get("items", {})
    candidates = []
    for row in master_df.itertuples(index=False):
        lid = int(row._1 if False else getattr(row, "_0", 0))
        # an toàn truy cập qua dict cột có dấu cách bằng Cách itertuples? Không, lấy từ df bên dưới!
    # Dùng to_dict cho an toàn với tên cột tiếng Việt có dấu cách
    candidates = []
    for rec in master_df.to_dict(orient="records"):
        lid = int(rec["Mã tin"])
        if str(lid) in seen_in_catalog:
            continue
        url = str(rec.get("Link") or "").strip()
        if not url.startswith("http"):
            continue
        exp = str(rec.get("ngay_het_han") or "")[:10]
        is_expired = bool(exp and exp < today_str)
        last_ver = items_state.get(str(lid), {}).get("last_verified_at", "")
        candidates.append((0 if is_expired else 1, last_ver, lid, url))

    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    if verify_limit > 0:
        candidates = candidates[:verify_limit]
    return [(lid, url) for _, _, lid, url in candidates]


def run_sync(
    pages: int = 20,
    verify_limit: int = 200,
    min_delay: float = 1.5,
    max_delay: float = 3.5,
    fetcher: Any = None,
    stealth_fetcher: Any = None,
    enable_stealth_fallback: Optional[bool] = None,
    master_path: Path = MASTER_PATH,
    state_path: Path = SYNC_STATE_PATH,
    status_path: Path = SYNC_STATUS_PATH,
    dashboard_json_path: Path = DASHBOARD_JSON_PATH,
    dry_run: bool = False,
    refresh_all_cards: bool = False,
) -> Dict[str, Any]:
    """Chạy đồng bộ 3 pha: Quét catalog (Insert/Update) -> Kiểm tra gỡ bài (Delete) -> Build JSON."""
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    today_str = now_dt.strftime("%Y-%m-%d")

    master_df = pd.read_csv(master_path, encoding="utf-8-sig")
    master_df["Mã tin"] = master_df["Mã tin"].astype(int)
    records_by_id: Dict[int, Dict[str, Any]] = {
        int(r["Mã tin"]): r for r in master_df.to_dict(orient="records")
    }
    state = load_sync_state(state_path)
    items_state: Dict[str, Dict[str, Any]] = state.setdefault("items", {})

    artifacts = None
    valid_qhs = set(mp.SUPPORTED_DISTRICTS)
    valid_types = set(mp.SUPPORTED_TYPES)

    def _get_artifacts():
        nonlocal artifacts
        if artifacts is None:
            artifacts = mp.load_artifacts()
        return artifacts

    added_ids: List[int] = []
    updated_ids: List[int] = []
    deleted_ids: List[int] = []
    seen_in_catalog: set = set()
    blocked_catalog = False
    blocked_verify = False
    skipped_unsupported = 0

    use_fallback = (
        enable_stealth_fallback
        if enable_stealth_fallback is not None
        else (stealth_fetcher is not None or fetcher is None)
    )
    if not use_fallback:
        stealth_ctx = nullcontext(None)
    elif stealth_fetcher is not None:
        stealth_ctx = sc.use_shared_stealth_fetcher(stealth_fetcher)
    else:
        stealth_ctx = sc.use_shared_stealth_fetcher()

    with stealth_ctx as active_stealth:
        # PHA 1: Quét các trang catalog mới nhất để INSERT & UPDATE
        for page in range(1, pages + 1):
            if page > 1 and max_delay > 0:
                sc.apply_rate_limit(min_delay, max_delay)
            cards, is_blocked = sc.extract_catalog_cards(
                page=page, fetcher=fetcher, stealth_fetcher=active_stealth
            )
            if is_blocked:
                blocked_catalog = True
                break
            if not cards:
                break

            for card in cards:
                lid_str = str(card["listing_id"])
                if not lid_str.isdigit():
                    continue
                lid = int(lid_str)
                seen_in_catalog.add(lid_str)
                existing = records_by_id.get(lid)
                prev_st = items_state.get(lid_str, {})
                prev_card_hash = prev_st.get("card_hash", "")

                if existing is None:
                    # Bản ghi thực sự mới -> cào chi tiết và INSERT
                    if max_delay > 0:
                        sc.apply_rate_limit(min_delay, max_delay)
                    details = sc.extract_property_details(
                        card["url"], fetcher=fetcher, stealth_fetcher=active_stealth
                    )
                    details["Mã tin"] = lid
                    clean_df = _preprocess_details_row(details, valid_qhs, valid_types)
                    if clean_df is None:
                        skipped_unsupported += 1
                        continue
                    preds = mp.predict_batch(clean_df, _get_artifacts())[0]
                    row_dict = _format_master_row(
                        clean_df, preds, sync_action="inserted", now_iso=now_iso, existing_order=0
                    )
                    records_by_id[lid] = row_dict
                    items_state[lid_str] = {
                        "card_hash": card["card_hash"],
                        "detail_hash": compute_detail_hash(details),
                        "last_seen_at": now_iso,
                        "last_verified_at": now_iso,
                    }
                    added_ids.append(lid)
                else:
                    # Bản ghi đã có -> chỉ fetch detail khi card_hash thay đổi (hoặc ép làm mới)
                    card_changed = bool(
                        refresh_all_cards
                        or (card["card_hash"] and prev_card_hash and card["card_hash"] != prev_card_hash)
                        or (card["card_hash"] and not prev_card_hash)
                    )
                    items_state.setdefault(lid_str, {})["last_seen_at"] = now_iso
                    items_state[lid_str]["last_verified_at"] = now_iso

                    if card_changed:
                        if max_delay > 0:
                            sc.apply_rate_limit(min_delay, max_delay)
                        details = sc.extract_property_details(
                            card["url"], fetcher=fetcher, stealth_fetcher=active_stealth
                        )
                        details["Mã tin"] = lid
                        new_detail_hash = compute_detail_hash(details)
                        old_detail_hash = prev_st.get("detail_hash") or compute_detail_hash(existing)
                        if new_detail_hash != old_detail_hash:
                            clean_df = _preprocess_details_row(details, valid_qhs, valid_types)
                            if clean_df is not None:
                                preds = mp.predict_batch(clean_df, _get_artifacts())[0]
                                row_dict = _format_master_row(
                                    clean_df,
                                    preds,
                                    sync_action="updated",
                                    now_iso=now_iso,
                                    existing_order=int(existing.get("display_order", 10)),
                                )
                                records_by_id[lid] = row_dict
                                items_state[lid_str]["detail_hash"] = new_detail_hash
                                updated_ids.append(lid)
                        items_state[lid_str]["card_hash"] = card["card_hash"]

        # PHA 2: Kiểm tra xoay vòng các tin cũ / hết hạn để DELETE nếu đã bị gỡ
        # Nếu Pha 1 đã bị chặn Cloudflare/403 thì bỏ qua Pha 2 để tránh xóa nhầm
        checked_count = 0
        if not blocked_catalog:
            updated_master_tmp = pd.DataFrame(list(records_by_id.values()))
            verify_targets = _select_verify_candidates(
                updated_master_tmp, state, seen_in_catalog, verify_limit, today_str
            )
            for lid, url in verify_targets:
                if checked_count > 0 and max_delay > 0:
                    sc.apply_rate_limit(min_delay, max_delay)
                status = sc.verify_listing_status(
                    url, fetcher=fetcher, stealth_fetcher=active_stealth
                )
                checked_count += 1
                lid_str = str(lid)
                if status == "blocked":
                    blocked_verify = True
                    break
                if status == "removed":
                    removed = records_by_id.pop(lid, None)
                    if removed is not None:
                        deleted_ids.append(lid)
                        items_state.pop(lid_str, None)
                        state.setdefault("deleted_history", []).append(
                            {
                                "id": lid,
                                "title": str(removed.get("Tiêu đề") or "")[:80],
                                "deleted_at": now_iso,
                                "reason": "removed_from_website",
                            }
                        )
                else:
                    items_state.setdefault(lid_str, {})["last_verified_at"] = now_iso

        stealth_used = bool(active_stealth is not None and getattr(active_stealth, "used_count", 0) > 0)
        stealth_requests = int(getattr(active_stealth, "used_count", 0) or 0)
        stealth_mode = str(getattr(active_stealth, "mode", "disabled") or "disabled")

    state["deleted_history"] = state.get("deleted_history", [])[-200:]
    state["last_run_utc"] = now_iso

    if blocked_catalog and not added_ids and not updated_ids and not deleted_ids:
        sync_status = "blocked_by_cloudflare"
        note = "Cloudflare/HTTP 403 chặn truy cập từ runner; giữ nguyên toàn bộ dữ liệu cũ."
    elif blocked_verify:
        sync_status = "partial_with_block_warning"
        note = f"Hoàn tất +{len(added_ids)} / ~{len(updated_ids)} / -{len(deleted_ids)}; tạm dừng check xóa khi gặp chặn bot."
    else:
        sync_status = "ok"
        note = f"Đồng bộ hoàn tất: +{len(added_ids)} mới, {len(updated_ids)} cập nhật, -{len(deleted_ids)} đã gỡ."

    summary = {
        "last_sync_utc": now_iso,
        "status": sync_status,
        "added": len(added_ids),
        "updated": len(updated_ids),
        "deleted": len(deleted_ids),
        "added_ids": added_ids,
        "updated_ids": updated_ids,
        "deleted_ids": deleted_ids,
        "catalog_seen": len(seen_in_catalog),
        "verified_checked": checked_count,
        "skipped_unsupported": skipped_unsupported,
        "active_count": len(records_by_id),
        "stealth_fallback_used": stealth_used,
        "stealth_requests": stealth_requests,
        "stealth_mode": stealth_mode,
        "use_runtime_today": bool(added_ids or updated_ids or deleted_ids),
        "note": note,
    }

    if not dry_run:
        out_df = pd.DataFrame(list(records_by_id.values()))
        master_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(master_path, index=False, encoding="utf-8-sig")
        save_sync_state(state, state_path)
        status_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        builder.build_dashboard_json(master_path, status_path, dashboard_json_path)

    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="24h Real Estate Sync (Insert/Update/Delete)")
    parser.add_argument("--pages", type=int, default=20, help="Số trang catalog mới nhất cần quét")
    parser.add_argument("--verify-limit", type=int, default=200, help="Số tin cũ kiểm tra gỡ bài mỗi lần chạy (0=tắt, -1=hết)")
    parser.add_argument("--min-delay", type=float, default=1.5)
    parser.add_argument("--max-delay", type=float, default=3.5)
    parser.add_argument("--dry-run", action="store_true", help="Chạy thử không ghi file")
    parser.add_argument("--refresh-all-cards", action="store_true", help="Ép kiểm tra lại các card trùng lặp")
    parser.add_argument(
        "--no-stealth-fallback",
        action="store_true",
        help="Tắt fallback sang StealthySession/StealthyFetcher khi gặp Challenge JS",
    )
    args = parser.parse_args(argv)

    res = run_sync(
        pages=args.pages,
        verify_limit=args.verify_limit,
        min_delay=args.min_delay,
        max_delay=args.max_delay,
        enable_stealth_fallback=not args.no_stealth_fallback,
        dry_run=args.dry_run,
        refresh_all_cards=args.refresh_all_cards,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
