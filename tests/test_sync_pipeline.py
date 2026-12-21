"""Kiểm thử cơ chế INSERT / UPDATE / DELETE và an toàn chống xóa nhầm."""

import json
from pathlib import Path
import shutil
import sys

import pandas as pd
from scrapling import Selector

DEMO_ROOT = Path(__file__).resolve().parents[1]
CRAWLER_DIR = DEMO_ROOT / "crawler"
if str(CRAWLER_DIR) not in sys.path:
    sys.path.insert(0, str(CRAWLER_DIR))

import sync_listings as sl  # noqa: E402


class _FakePage:
    """Giả lập response từ Fetcher có Selector CSS + status + url + text."""

    def __init__(self, html: str, status: int = 200, url: str = ""):
        self._sel = Selector(html)
        self.status = status
        self.status_code = status
        self.text = html
        self.url = url

    def css(self, query: str):
        return self._sel.css(query)


class _MockFetcher:
    """Giả lập website batdongsan.com.vn cho kịch bản Insert/Update/Delete."""

    def __init__(self, routes: dict[str, tuple[int, str, str]]):
        self.routes = routes

    def get(self, url: str, **kwargs):
        base = url.split("?")[0]
        if url in self.routes:
            status, final_url, html = self.routes[url]
        elif base in self.routes:
            status, final_url, html = self.routes[base]
        else:
            status, final_url, html = (
                404,
                base,
                "<html><body>Tin đăng không tồn tại</body></html>",
            )
        return _FakePage(html=html, status=status, url=final_url or url)


def _detail_html(title: str, addr: str, price: str, area: str, extra: str = "") -> str:
    return f"""
    <html><body>
      <h1 class="re__pr-title">{title}</h1>
      <span class="re__address-line-1">{addr}</span>
      <div class="re__pr-specs-content-item">
        <span class="re__pr-specs-content-item-title">Khoảng giá</span>
        <span class="re__pr-specs-content-item-value">{price}</span>
      </div>
      <div class="re__pr-specs-content-item">
        <span class="re__pr-specs-content-item-title">Diện tích</span>
        <span class="re__pr-specs-content-item-value">{area}</span>
      </div>
      <div class="re__pr-specs-content-item">
        <span class="re__pr-specs-content-item-title">Pháp lý</span>
        <span class="re__pr-specs-content-item-value">Sổ hồng</span>
      </div>
      <div class="re__pr-specs-content-item">
        <span class="re__pr-specs-content-item-title">Số phòng ngủ</span>
        <span class="re__pr-specs-content-item-value">3 phòng</span>
      </div>
      <div class="re__pr-specs-content-item">
        <span class="re__pr-specs-content-item-title">Số tầng</span>
        <span class="re__pr-specs-content-item-value">3 tầng</span>
      </div>
      <div class="re__pr-short-info-item">
        <span class="title">Ngày đăng</span>
        <span class="value">20/12/2026</span>
      </div>
      <div class="re__pr-short-info-item">
        <span class="title">Ngày hết hạn</span>
        <span class="value">30/12/2026</span>
      </div>
      <div class="re__section-body re__detail-content">
        Nhà đẹp hẻm xe hơi {extra}
      </div>
      <iframe class="lazyload" data-src="https://maps.google.com/?q=10.75,106.72&z=15"></iframe>
    </body></html>
    """


def _catalog_html(cards: list[tuple[str, str, str, str]]) -> str:
    items = []
    for href, title, price, area in cards:
        items.append(
            f"""
            <div class="re__card-full">
              <a class="js__product-link-for-product-id" href="{href}">
                <h3 class="pr-title">{title}</h3>
              </a>
              <span class="re__card-config-price">{price}</span>
              <span class="re__card-config-area">{area}</span>
              <div class="re__card-location"><span>Quận 7</span></div>
            </div>
            """
        )
    return f"<html><body><div class='re__srp-list'>{''.join(items)}</div></body></html>"


def _seed_workspace(tmp_path: Path):
    master = DEMO_ROOT / "data" / "listings_master.csv"
    df = pd.read_csv(master, encoding="utf-8-sig").head(4).copy()
    # Chọn 4 mẫu rõ ràng: giữ nguyên, sẽ UPDATE, sẽ DELETE (404), và sẽ kiểm tra block 403
    ids = df["Mã tin"].astype(int).tolist()
    tmp_master = tmp_path / "listings_master.csv"
    df.to_csv(tmp_master, index=False, encoding="utf-8-sig")

    state_items = {}
    for _, row in df.iterrows():
        lid = str(int(row["Mã tin"]))
        state_items[lid] = {
            "card_hash": "old_hash_" + lid,
            "detail_hash": sl.compute_detail_hash(row.to_dict()),
            "last_seen_at": "2026-12-01T00:00:00Z",
            "last_verified_at": "2026-12-01T00:00:00Z",
        }
    tmp_state = tmp_path / "sync_state.json"
    sl.save_sync_state({"items": state_items, "deleted_history": []}, tmp_state)
    return ids, df, tmp_master, tmp_state


def test_insert_update_delete_cycle(tmp_path: Path):
    ids, df, tmp_master, tmp_state = _seed_workspace(tmp_path)
    tmp_status = tmp_path / "sync_status.json"
    tmp_json = tmp_path / "dashboard_data.json"

    upd_id = ids[0]
    del_id = ids[1]
    keep_url_unchanged = str(df.iloc[2]["Link"]).split("?")[0]
    keep_url_active = str(df.iloc[3]["Link"]).split("?")[0]
    upd_url = str(df.iloc[0]["Link"]).split("?")[0]
    del_url = str(df.iloc[1]["Link"]).split("?")[0]
    new_id = 99887766
    new_href = f"/ban-nha-rieng-phuong-tan-quy-quan-7-pr{new_id}"

    # Cho phép khớp card_hash của mẫu 2 để kiểm tra case "không thay đổi"
    unchanged_card_hash = sl.sc.compute_fields_hash(
        ["Tựa gốc không đổi", "8 tỷ", "60 m²", "Quận 7"]
    )
    st = sl.load_sync_state(tmp_state)
    st["items"][str(ids[2])]["card_hash"] = unchanged_card_hash
    sl.save_sync_state(st, tmp_state)

    catalog_url = "https://batdongsan.com.vn/ban-nha-dat-tp-hcm?avrs=1"
    routes = {
        catalog_url: (
            200,
            catalog_url,
            _catalog_html(
                [
                    (new_href, "Nhà mới Quận 7 hẻm 6m", "9,5 tỷ", "72 m²"),
                    (upd_url, "Giá mới cập nhật", "18,8 tỷ", "90 m²"),
                    (keep_url_unchanged, "Tựa gốc không đổi", "8 tỷ", "60 m²"),
                ]
            ),
        ),
        f"https://batdongsan.com.vn{new_href}": (
            200,
            f"https://batdongsan.com.vn{new_href}",
            _detail_html(
                "Nhà mới Quận 7 hẻm 6m",
                "Đường 15, Phường Tân Quy, Quận 7, Hồ Chí Minh",
                "9,5 tỷ",
                "72 m²",
                "mặt tiền 4.5m",
            ),
        ),
        upd_url: (
            200,
            upd_url,
            _detail_html(
                "Giá mới cập nhật Quận 7",
                "Phường Phú Mỹ, Quận 7, Hồ Chí Minh",
                "18,8 tỷ",
                "90 m²",
                "cập nhật giá bán",
            ),
        ),
        del_url: (404, del_url, "<html><body>Tin đăng không tồn tại</body></html>"),
        keep_url_active: (
            200,
            keep_url_active,
            _detail_html(
                "Tin còn sống",
                "Phường Tân Hưng, Quận 7, Hồ Chí Minh",
                "11 tỷ",
                "80 m²",
            ),
        ),
    }

    summary = sl.run_sync(
        pages=1,
        verify_limit=10,
        min_delay=0,
        max_delay=0,
        fetcher=_MockFetcher(routes),
        master_path=tmp_master,
        state_path=tmp_state,
        status_path=tmp_status,
        dashboard_json_path=tmp_json,
    )

    assert summary["added"] == 1
    assert summary["updated"] == 1
    assert summary["deleted"] == 1
    assert new_id in summary["added_ids"]
    assert upd_id in summary["updated_ids"]
    assert del_id in summary["deleted_ids"]
    assert summary["active_count"] == 4

    out_df = pd.read_csv(tmp_master, encoding="utf-8-sig")
    out_ids = set(out_df["Mã tin"].astype(int).tolist())
    assert new_id in out_ids
    assert del_id not in out_ids
    assert float(out_df.loc[out_df["Mã tin"] == upd_id, "gia_ty"].iloc[0]) == 18.8

    payload = json.loads(tmp_json.read_text(encoding="utf-8"))
    assert payload["total_active"] == 4
    new_item = next(x for x in payload["raw_listings"] if x["id"] == new_id)
    assert len(new_item["models"]) == 5
    assert all(v > 0 for v in new_item["models"])


def test_cloudflare_403_never_deletes_records(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(sl.sc.time, "sleep", lambda _: None)
    _, _, tmp_master, tmp_state = _seed_workspace(tmp_path)
    tmp_status = tmp_path / "sync_status.json"
    tmp_json = tmp_path / "dashboard_data.json"

    # Toàn bộ request trả về Cloudflare 403 -> không được xóa bất kỳ bản ghi nào
    blocked_routes = {
        "https://batdongsan.com.vn/ban-nha-dat-tp-hcm?avrs=1": (
            403,
            "https://batdongsan.com.vn/ban-nha-dat-tp-hcm?avrs=1",
            "<html><title>Just a moment...</title></html>",
        )
    }

    summary = sl.run_sync(
        pages=1,
        verify_limit=10,
        min_delay=0,
        max_delay=0,
        fetcher=_MockFetcher(blocked_routes),
        master_path=tmp_master,
        state_path=tmp_state,
        status_path=tmp_status,
        dashboard_json_path=tmp_json,
    )

    assert summary["status"] == "blocked_by_cloudflare"
    assert summary["deleted"] == 0
    assert summary["active_count"] == 4


class _FakeStealthResponse:
    """Giả lập Scrapling Response thực tế: .html_content đầy đủ, .text rỗng."""

    def __init__(self, html: str, status: int = 200, url: str = ""):
        self._sel = Selector(html)
        self.status = status
        self.html_content = html
        self.body = html.encode("utf-8")
        self.text = ""
        self.url = url

    def css(self, query: str):
        return self._sel.css(query)


def test_js_challenge_triggers_shared_stealth_session_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(sl.sc.time, "sleep", lambda _: None)
    ids, df, tmp_master, tmp_state = _seed_workspace(tmp_path)
    tmp_status = tmp_path / "sync_status.json"
    tmp_json = tmp_path / "dashboard_data.json"

    upd_id = ids[0]
    del_id = ids[1]
    upd_url = str(df.iloc[0]["Link"]).split("?")[0]
    del_url = str(df.iloc[1]["Link"]).split("?")[0]
    keep_url_unchanged = str(df.iloc[2]["Link"]).split("?")[0]
    keep_url_active = str(df.iloc[3]["Link"]).split("?")[0]
    new_id = 88776655
    new_href = f"/ban-nha-rieng-phuong-tan-quy-quan-7-pr{new_id}"
    catalog_url = "https://batdongsan.com.vn/ban-nha-dat-tp-hcm?avrs=1"

    unchanged_card_hash = sl.sc.compute_fields_hash(
        ["Tựa gốc không đổi", "8 tỷ", "60 m²", "Quận 7"]
    )
    st = sl.load_sync_state(tmp_state)
    st["items"][str(ids[2])]["card_hash"] = unchanged_card_hash
    sl.save_sync_state(st, tmp_state)

    # HTTP chính trả Challenge JS ở trang catalog đầu tiên
    challenge_html = "<html><title>Just a moment...</title><body>cf-chl challenge-platform</body></html>"
    primary_routes = {
        catalog_url: (403, catalog_url, challenge_html),
    }

    stealth_routes = {
        catalog_url: (
            200,
            catalog_url,
            _catalog_html(
                [
                    (new_href, "Nhà fallback stealth", "10,2 tỷ", "80 m²"),
                    (upd_url, "Giá cập nhật qua stealth", "21,5 tỷ", "95 m²"),
                    (keep_url_unchanged, "Tựa gốc không đổi", "8 tỷ", "60 m²"),
                ]
            ),
        ),
        f"https://batdongsan.com.vn{new_href}": (
            200,
            f"https://batdongsan.com.vn{new_href}",
            _detail_html(
                "Nhà fallback stealth",
                "Đường 15, Phường Tân Quy, Quận 7, Hồ Chí Minh",
                "10,2 tỷ",
                "80 m²",
            ),
        ),
        upd_url: (
            200,
            upd_url,
            _detail_html(
                "Giá cập nhật qua stealth",
                "Phường Phú Mỹ, Quận 7, Hồ Chí Minh",
                "21,5 tỷ",
                "95 m²",
            ),
        ),
        del_url: (404, del_url, "<html><body>Tin đăng không tồn tại</body></html>"),
        keep_url_active: (
            200,
            keep_url_active,
            _detail_html(
                "Tin còn sống",
                "Phường Tân Hưng, Quận 7, Hồ Chí Minh",
                "11 tỷ",
                "80 m²",
            ),
        ),
    }

    lifecycle = {"starts": 0, "closes": 0, "fetched_urls": []}

    class _FakeStealthSession:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def start(self):
            lifecycle["starts"] += 1

        def fetch(self, url: str, **kwargs):
            lifecycle["fetched_urls"].append(url)
            base = url.split("?")[0]
            status, final_url, html = stealth_routes.get(
                url,
                stealth_routes.get(
                    base, (404, base, "<html><body>Tin đăng không tồn tại</body></html>")
                ),
            )
            return _FakeStealthResponse(html=html, status=status, url=final_url or url)

        def close(self):
            lifecycle["closes"] += 1

    shared_stealth = sl.sc.SharedStealthFetcher(session_cls=_FakeStealthSession)
    summary = sl.run_sync(
        pages=1,
        verify_limit=10,
        min_delay=0,
        max_delay=0,
        fetcher=_MockFetcher(primary_routes),
        stealth_fetcher=shared_stealth,
        enable_stealth_fallback=True,
        master_path=tmp_master,
        state_path=tmp_state,
        status_path=tmp_status,
        dashboard_json_path=tmp_json,
    )

    # Phải mở đúng 1 phiên StealthySession dùng chung và đóng gọn sau khi sync xong
    assert lifecycle["starts"] == 1
    assert lifecycle["closes"] == 1
    assert summary["stealth_fallback_used"] is True
    assert summary["stealth_mode"] == "session"
    assert summary["stealth_requests"] == len(lifecycle["fetched_urls"]) == 5
    assert summary["status"] == "ok"
    assert summary["added"] == 1
    assert summary["updated"] == 1
    assert summary["deleted"] == 1
    assert new_id in summary["added_ids"]
    assert upd_id in summary["updated_ids"]
    assert del_id in summary["deleted_ids"]


def test_stealth_fallback_one_shot_when_no_session_context(tmp_path: Path):
    calls = []

    class _ChallengeFetcher:
        def get(self, url: str, **kwargs):
            return _FakePage(
                html="<html><body>Enable JavaScript and cookies to continue</body></html>",
                status=200,
                url=url,
            )

    class _OneShotStealthFetcher:
        @classmethod
        def fetch(cls, url: str, **kwargs):
            calls.append((url, kwargs))
            return _FakeStealthResponse(
                html="<html><body><h1 class='re__pr-title'>OK</h1></body></html>",
                status=200,
                url=url,
            )

    shared = sl.sc.SharedStealthFetcher(
        session_cls=None,
        fetcher_cls=_OneShotStealthFetcher,
    )
    resp = sl.sc.fetch_page_with_retry(
        "https://batdongsan.com.vn/test-pr123",
        fetcher_override=_ChallengeFetcher(),
        stealth_fetcher=shared,
        enable_stealth_fallback=True,
    )
    assert len(calls) == 1
    assert shared.mode == "one_shot"
    assert resp.css("h1::text").get() == "OK"


def test_stealth_fallback_still_blocked_never_deletes_records(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(sl.sc.time, "sleep", lambda _: None)
    _, _, tmp_master, tmp_state = _seed_workspace(tmp_path)
    tmp_status = tmp_path / "sync_status.json"
    tmp_json = tmp_path / "dashboard_data.json"
    catalog_url = "https://batdongsan.com.vn/ban-nha-dat-tp-hcm?avrs=1"

    class _StillBlockedSession:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def start(self):
            pass

        def fetch(self, url: str, **kwargs):
            return _FakeStealthResponse(
                html="<html><title>Attention Required!</title><body>Verify you are human</body></html>",
                status=403,
                url=url,
            )

        def close(self):
            pass

    blocked_http = _MockFetcher(
        {catalog_url: (403, catalog_url, "<html><title>Just a moment...</title></html>")}
    )
    shared = sl.sc.SharedStealthFetcher(
        session_cls=_StillBlockedSession,
        fetcher_cls=None,
    )

    summary = sl.run_sync(
        pages=1,
        verify_limit=10,
        min_delay=0,
        max_delay=0,
        fetcher=blocked_http,
        stealth_fetcher=shared,
        enable_stealth_fallback=True,
        master_path=tmp_master,
        state_path=tmp_state,
        status_path=tmp_status,
        dashboard_json_path=tmp_json,
    )

    assert summary["stealth_fallback_used"] is True
    assert summary["stealth_mode"] == "session"
    assert summary["status"] == "blocked_by_cloudflare"
    assert summary["deleted"] == 0
    assert summary["active_count"] == 4
