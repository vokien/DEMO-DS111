# DEMO-DS111 — Dashboard Tư Vấn BĐS TP.HCM & Đồng Bộ Dữ Liệu 24h

Triển khai giao diện tĩnh [index.html](./index.html) (`consultant_dashboard_demo.html`) qua **GitHub Pages** kết hợp **GitHub Actions** cào & đồng bộ dữ liệu tự động mỗi 24 giờ từ `batdongsan.com.vn` (tái sử dụng `PTDL_11-2026/01_crawling`, `02_preprocessing`, và `04_modeling/kaggle_final/delivery/`).

## Cấu trúc dự án

- `index.html`: Giao diện 3 màn hình (Tổng quan thị trường, Bản đồ & Tìm nhà, Thẩm định & So sánh). Khi chạy trên HTTP/GitHub Pages tự tải dữ liệu mới từ `./data/dashboard_data.json` (và có fallback dữ liệu nhúng khi mở trực tiếp `file://`).
- `crawler/scrapling_crawler.py`: Tái sử dụng từ `01_crawling/scrapling_crawler.py`, bổ sung quét card catalog (`card_hash`) và kiểm tra tin bị gỡ (`verify_listing_status`).
- `crawler/sync_listings.py`: Thực thi cơ chế 3 trạng thái mỗi 24h:
  1. **Thêm mới (`INSERT`)**: Phát hiện `Mã tin` chưa có -> cào chi tiết -> tiền xử lý -> dự đoán 5 mô hình (`LGBM_Tweedie`, `XGB`, `OLS`, `Poly`, `Simple`) -> thêm vào `data/listings_master.csv`.
  2. **Cập nhật (`UPDATE`)**: So sánh `card_hash` / `detail_hash` -> chỉ cào lại chi tiết và tính lại dự đoán khi thông tin thực sự thay đổi.
  3. **Xóa (`DELETE`)**: Kiểm tra xoay vòng tin cũ/hết hạn (`--verify-limit 200`) -> chỉ xóa khỏi `listings_master.csv` & `dashboard_data.json` khi chắc chắn HTTP 404/redirect/báo đã gỡ (tuyệt đối không xóa nhầm khi gặp Cloudflare 403/429).
- `crawler/build_dashboard_data.py`: Tổng hợp lại `SEGMENT_STATS`, `COMPACT`, `RAW_LISTINGS`, và `sync_meta` ra `data/dashboard_data.json`.
- `.github/workflows/crawl-sync-24h.yml`: Lịch chạy `cron: "0 17 * * *"` (00:00 giờ Việt Nam hàng ngày) + `workflow_dispatch`.
- `.github/workflows/deploy-pages.yml`: Tự động triển khai GitHub Pages khi `index.html` hoặc `data/dashboard_data.json` cập nhật.

## Chạy thử cục bộ

```powershell
python -m pip install -r requirements.txt
pytest -q
python crawler/sync_listings.py --pages 3 --verify-limit 20 --dry-run
```
