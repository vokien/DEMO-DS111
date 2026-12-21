"""Chọn lọc và biến đổi đặc trưng cho mô hình dự đoán giá nhà."""

ROAD_REF_CATEGORY = "osm_road_Khu dân cư (residential)"
COMMON_NUM_FEATURES = [
    "dien_tich_m2",
    "mat_tien_m",
    "duong_vao_m",
    "so_phong_ngu",
    "so_tang",
    "loai_tin_ord",
    "mat_tien_m_missing",
    "duong_vao_m_missing",
    "so_phong_ngu_missing",
    "so_tang_missing",
    "co_via_he",
    "hem_xe_hoi",
    "log_dist_cbd",
    "dist_chronic_flood_m",
    "flood_score_1km",
    "dist_water_m",
    "elevation_m",
    "dist_major_road_m",
]
COMMON_OHE_FEATURES = [
    "loai_bds_Biệt thự liền kề",
    "loai_bds_Nhà mặt phố",
    "loai_bds_Shophouse",
    "phap_ly_nhom_Hợp đồng mua bán",
    "phap_ly_nhom_Khác",
    "phap_ly_nhom_Sổ đỏ/Sổ hồng",
    "phap_ly_nhom_Đang chờ sổ",
    "noi_that_nhom_Cơ bản",
    "noi_that_nhom_Không nội thất/Thô",
    "noi_that_nhom_Đầy đủ",
]
WC_FEATURES = ["so_wc", "so_wc_missing"]
STRUCT4_LOG_COLS = (
    "dien_tich_m2",
    "mat_tien_m",
    "duong_vao_m",
    "so_phong_ngu",
)
VALID_VERSIONS = {"v1_with_wc", "v2_no_wc"}


def get_selected_columns(version="v1_with_wc"):
    """Trả về danh sách cột số và One-Hot chọn lọc theo phiên bản."""
    if version not in VALID_VERSIONS:
        raise ValueError(
            f"version phải thuộc {sorted(VALID_VERSIONS)}, nhận: {version}"
        )
    cols = list(COMMON_NUM_FEATURES)
    if version == "v1_with_wc":
        cols.extend(WC_FEATURES)
    cols.extend(COMMON_OHE_FEATURES)
    return cols
