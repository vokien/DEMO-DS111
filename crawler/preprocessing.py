import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer


# Ánh xạ phường thuộc TP. Thủ Đức (cũ & mới) về 3 quận: Q2, Q9, Thủ Đức
PHUONG_THU_DUC_TO_QUAN = {
    # Quận 2
    "Phường Thảo Điền": "Quận 2",
    "Phường Thạnh Mỹ Lợi": "Quận 2",
    "Phường An Khánh": "Quận 2",
    "Phường An Phú": "Quận 2",
    "Phường An Lợi Đông": "Quận 2",
    "Phường Thủ Thiêm": "Quận 2",
    "Phường Bình An": "Quận 2",
    "Phường Bình Khánh": "Quận 2",
    "Phường Bình Trưng": "Quận 2",
    "Phường Bình Trưng Đông": "Quận 2",
    "Phường Bình Trưng Tây": "Quận 2",
    "Phường Cát Lái": "Quận 2",
    # Quận 9
    "Phường Phú Hữu": "Quận 9",
    "Phường Long Trường": "Quận 9",
    "Phường Long Bình": "Quận 9",
    "Phường Long Phước": "Quận 9",
    "Phường Long Thạnh Mỹ": "Quận 9",
    "Phường Trường Thạnh": "Quận 9",
    "Phường Hiệp Phú": "Quận 9",
    "Phường Tân Phú": "Quận 9",
    "Phường Phước Bình": "Quận 9",
    "Phường Phước Long": "Quận 9",
    "Phường Phước Long A": "Quận 9",
    "Phường Phước Long B": "Quận 9",
    "Phường Tăng Nhơn Phú": "Quận 9",
    "Phường Tăng Nhơn Phú A": "Quận 9",
    "Phường Tăng Nhơn Phú B": "Quận 9",
    # Quận Thủ Đức
    "Phường Hiệp Bình": "Quận Thủ Đức",
    "Phường Hiệp Bình Phước": "Quận Thủ Đức",
    "Phường Hiệp Bình Chánh": "Quận Thủ Đức",
    "Phường Linh Trung": "Quận Thủ Đức",
    "Phường Linh Tây": "Quận Thủ Đức",
    "Phường Linh Chiểu": "Quận Thủ Đức",
    "Phường Linh Đông": "Quận Thủ Đức",
    "Phường Linh Xuân": "Quận Thủ Đức",
    "Phường Bình Thọ": "Quận Thủ Đức",
    "Phường Trường Thọ": "Quận Thủ Đức",
    "Phường Tam Bình": "Quận Thủ Đức",
    "Phường Tam Phú": "Quận Thủ Đức",
    "Phường Bình Chiểu": "Quận Thủ Đức",
}

# Ánh xạ phường/xã mới (sau 07/2025) về 24 quận/huyện TP.HCM
PHUONG_XA_TO_QUAN = {
    "Phường Bình Trưng": "Quận 2",
    "Phường Cát Lái": "Quận 2",
    "Phường An Khánh": "Quận 2",
    "Phường Long Bình": "Quận 9",
    "Phường Long Trường": "Quận 9",
    "Phường Phước Long": "Quận 9",
    "Phường Long Phước": "Quận 9",
    "Phường Tăng Nhơn Phú": "Quận 9",
    "Phường Hiệp Bình": "Quận Thủ Đức",
    "Phường Tam Bình": "Quận Thủ Đức",
    "Xã Nhà Bè": "Huyện Nhà Bè",
    "Phường Tân Mỹ": "Quận 7",
    "Phường Phú Thuận": "Quận 7",
    "Phường Tân Hưng": "Quận 7",
    "Phường Tân Hưng Thuận": "Quận 12",
    "Phường Tân Thuận": "Quận 7",
    "Phường Gò Vấp": "Quận Gò Vấp",
    "Phường An Nhơn": "Quận Gò Vấp",
    "Phường Hạnh Thông": "Quận Gò Vấp",
    "Phường Tân Sơn Nhì": "Quận Tân Phú",
    "Xã Bình Hưng": "Huyện Bình Chánh",
    "Xã Tân Vĩnh Lộc": "Huyện Bình Chánh",
    "Phường Sài Gòn": "Quận 1",
    "Phường An Lạc": "Quận Bình Tân",
    "Phường Xóm Chiếu": "Quận 4",
    "Phường Thới An": "Quận 12",
    "Phường Đông Hưng Thuận": "Quận 12",
    "Phường Hòa Hưng": "Quận 10",
    "Phường Thạnh Mỹ Tây": "Quận Bình Thạnh",
}


def tach_so_tu_chuoi(val):
    """Tách giá trị số thực từ chuỗi có đơn vị (định dạng VN: '.' là hàng nghìn, ',' là thập phân)."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    s = s.replace(".", "").replace(",", ".")
    match = re.search(r"[\d.]+", s)
    return float(match.group()) if match else np.nan


def chuan_hoa_gia_ty(row):
    """Chuẩn hóa Khoảng giá về đơn vị tỷ VNĐ; 'Thỏa thuận' trả về np.nan."""
    val = row["Khoảng giá"]
    if pd.isna(val):
        return np.nan

    s = str(val).strip().lower()
    if "thỏa thuận" in s:
        return np.nan

    num = tach_so_tu_chuoi(s)
    if pd.isna(num):
        return np.nan

    if "triệu/m" in s:
        dien_tich = row["dien_tich_m2"]
        if pd.isna(dien_tich):
            return np.nan
        return (num * dien_tich) / 1000.0
    if "triệu" in s:
        return num / 1000.0
    if "tỷ" in s:
        return num
    return np.nan


def trich_xuat_quan_huyen(dia_chi):
    """Trích xuất và chuẩn hóa Quận/Huyện về 24 đơn vị (tách Q2/Q9/Thủ Đức)."""
    if pd.isna(dia_chi):
        return np.nan
    parts = [p.strip() for p in str(dia_chi).split(",") if p.strip()]
    if len(parts) < 2:
        return np.nan

    khu_vuc = parts[-2]
    if khu_vuc == "Thành phố Thủ Đức" and len(parts) >= 3:
        phuong = parts[-3]
        return PHUONG_THU_DUC_TO_QUAN.get(phuong, khu_vuc)
    return PHUONG_XA_TO_QUAN.get(khu_vuc, khu_vuc)


def chuan_hoa_quan_huyen(khu_vuc):
    """Chuẩn hóa tên phường/xã về 24 quận/huyện TP.HCM."""
    if pd.isna(khu_vuc):
        return np.nan
    s = str(khu_vuc).strip()
    return PHUONG_XA_TO_QUAN.get(s, s)


def trich_xuat_loai_bds(link):
    """Trích xuất loại hình bất động sản từ URL Link."""
    if pd.isna(link):
        return "Khác"
    s = str(link).lower()
    if "ban-nha-biet-thu-lien-ke" in s:
        return "Biệt thự liền kề"
    if "ban-nha-mat-pho" in s:
        return "Nhà mặt phố"
    if "ban-shophouse" in s:
        return "Shophouse"
    if "ban-nha-rieng" in s:
        return "Nhà riêng"
    return "Khác"


def chuan_hoa_chuoi_nfc(val):
    """Chuẩn hóa chuỗi về Unicode NFC và bỏ khoảng trắng thừa."""
    return unicodedata.normalize("NFC", str(val).strip())


def gom_nhom_phap_ly(val):
    """Chuẩn hóa các biến thể của cột Pháp lý về 5 nhóm chính."""
    if pd.isna(val):
        return "Chưa rõ"
    s = chuan_hoa_chuoi_nfc(val).lower()
    if "chờ sổ" in s:
        return "Đang chờ sổ"
    if "vi bằng" in s and "sổ" not in s:
        return "Khác"
    if any(
        k in s
        for k in ["sổ", "so hong", "so do", "hoàn công", "chính chủ", "shr"]
    ):
        return "Sổ đỏ/Sổ hồng"
    if any(k in s for k in ["hợp đồng", "hđmb", "hdmb", "mua bán"]):
        return "Hợp đồng mua bán"
    return "Khác"


def gom_nhom_noi_that(val):
    """Chuẩn hóa các biến thể của cột Nội thất về 4 nhóm."""
    if pd.isna(val):
        return "Chưa rõ"
    s = chuan_hoa_chuoi_nfc(val).lower()
    if not s or s.isdigit():
        return "Chưa rõ"
    if any(
        k in s
        for k in ["không", "thô", "trống", "nhà trống", "nguyên bản"]
    ):
        return "Không nội thất/Thô"
    if any(
        k in s
        for k in [
            "đầy đủ", "full", "cao cấp", "đẹp", "hoàn thiện",
            "dọn vào", "sang trọng", "xịn", "tiện nghi",
            "tivi", "tủ lạnh", "máy lạnh",
        ]
    ):
        return "Đầy đủ"
    if any(
        k in s
        for k in [
            "cơ bản", "căn bản", "tương đối", "dính tường",
            "liền tường", "có nt", "rèm", "một số",
        ]
    ):
        return "Cơ bản"
    return "Cơ bản"


def tien_xu_ly_buoc_1(df_raw):
    """Bước 1: Xóa dòng lỗi crawl, xóa trùng Mã tin, bỏ cột hướng, chuẩn hóa giá & quận/huyện."""
    # Bước 1.1: Tạo bản sao dữ liệu gốc để không làm thay đổi df_raw
    df = df_raw.copy()

    # Bước 1.2: Xóa 128 dòng lỗi crawl (chỉ có Link) và 3 dòng trùng Mã tin
    df.dropna(axis="index", subset=["Mã tin"], inplace=True)
    df.drop_duplicates(subset=["Mã tin"], keep="first", inplace=True)

    # Bước 1.3: Bỏ 2 cột Hướng nhà và Hướng ban công do tỷ lệ missing quá cao (~79%-88%)
    col_drop = [c for c in ["Hướng nhà", "Hướng ban công"] if c in df.columns]
    df.drop(columns=col_drop, inplace=True)

    # Bước 1.4: Chuẩn hóa Diện tích (m²), Khoảng giá (tỷ VNĐ) và Quận/Huyện (hệ 2021-2025)
    df["dien_tich_m2"] = df["Diện tích"].apply(tach_so_tu_chuoi)
    df["gia_ty"] = df.apply(chuan_hoa_gia_ty, axis="columns")
    df["quan_huyen"] = df["Địa chỉ"].apply(trich_xuat_quan_huyen)

    df.reset_index(drop=True, inplace=True)
    return df


def tien_xu_ly_buoc_2(df_step1):
    """Bước 2: Tách số các cột định lượng, chuẩn hóa nhóm chữ, sửa tọa độ lỗi và lọc giá hợp lệ."""
    df = df_step1.copy()

    # Bước 2.1: Loại bỏ các dòng có giá 'Thỏa thuận' (gia_ty bị NaN) vì là biến mục tiêu
    df.dropna(axis="index", subset=["gia_ty"], inplace=True)

    # Bước 2.2: Tách giá trị số cho các cột đặc trưng định lượng
    df["mat_tien_m"] = df["Mặt tiền"].apply(tach_so_tu_chuoi)
    df["duong_vao_m"] = df["Đường vào"].apply(tach_so_tu_chuoi)
    df["so_phong_ngu"] = df["Số phòng ngủ"].apply(tach_so_tu_chuoi)
    df["so_wc"] = df["Số phòng tắm, vệ sinh"].apply(tach_so_tu_chuoi)
    df["so_tang"] = df["Số tầng"].apply(tach_so_tu_chuoi)

    # Bước 2.3: Trích xuất loại BĐS từ Link và chuẩn hóa nhóm Pháp lý, Nội thất
    df["loai_bds"] = df["Link"].apply(trich_xuat_loai_bds)
    df["phap_ly_nhom"] = df["Pháp lý"].apply(gom_nhom_phap_ly)
    df["noi_that_nhom"] = df["Nội thất"].apply(gom_nhom_noi_that)

    # Bước 2.4: Ép kiểu thời gian và Mã tin
    df["Mã tin"] = df["Mã tin"].astype("int64")
    df["ngay_dang"] = pd.to_datetime(df["Ngày đăng"], format="%d/%m/%Y", errors="coerce")
    df["ngay_het_han"] = pd.to_datetime(df["Ngày hết hạn"], format="%d/%m/%Y", errors="coerce")

    # Bước 2.5: Xử lý 22 dòng lỗi tọa độ Hà Nội (Latitude > 12) bằng trung vị theo từng quận/huyện
    mask_hn = df["Latitude"] > 12
    df.loc[mask_hn, ["Latitude", "Longitude"]] = np.nan
    df["Latitude"] = df["Latitude"].fillna(df.groupby("quan_huyen")["Latitude"].transform("median"))
    df["Longitude"] = df["Longitude"].fillna(df.groupby("quan_huyen")["Longitude"].transform("median"))

    df.reset_index(drop=True, inplace=True)
    return df


# Bộ mẫu regex khôi phục giá trị thiếu từ Tiêu đề & Mô tả
PAT_TRAP_MT = re.compile(
    r"(?:cách|ra|tới|đến)\s+(?:mặt\s*tiền|\bmt\b)\s*"
    r"\d+(?:[.,]\d+)?\s*(?:m|mét)\b"
    r"|(?:mặt\s*tiền|\bmt\b)\s+(?:đường|hẻm|trước|sau)\s*"
    r"(?:rộng|lớn)?\s*\d+(?:[.,]\d+)?\s*(?:m|mét)\b"
)
PAT_MT_KW = re.compile(
    r"(?<!đường\s)(?<!hẻm\s)(?<!ngõ\s)(?<!lề\s)"
    r"(?:mặt\s*tiền|bề\s*ngang|ngang|\bmt\b)\s*"
    r"(?:nhà|đất|lớn|rộng|đẹp|chuẩn|vuông)?\s*[:=]?\s*"
    r"(\d+(?:[.,]\d+)?)\s*(?:m|mét)\b"
)
PAT_MT_DIM = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(?:m|mét)?\s*[x×*]\s*"
    r"(\d+(?:[.,]\d+)?)\s*(?:m|mét)?\b"
)
PAT_MT_RONG = re.compile(
    r"(?<!mở\s)(?<!đường\s)(?<!sá\s)(?<!hẻm\s)(?<!ngõ\s)"
    r"(?<!vỉa\s)(?<!lề\s)(?<!hành\s)(?<!nhựa\s)"
    r"\brộng\s*[:=]?\s*(\d+(?:[.,]\d+)?)\s*(?:m|mét)\b"
)

PAT_TRAP_DV = re.compile(
    r"(?:cách|ra|tới|đến)\s+(?:mặt\s*tiền\s+đường|mặt\s*tiền|\bmt\b|"
    r"đường(?:\s+[^\d,.\n]{1,25})?|hẻm|ngã\s*\w+)\s*"
    r"\d+(?:[.,]\d+)?\s*(?:m|mét)\b"
    r"|(?:cách|ra)\s+\d+(?:[.,]\d+)?\s*(?:m|mét)\b"
    r"|(?:dự\s*phóng|quy\s*hoạch|tương\s*lai|mở\s*rộng)\s+"
    r"(?:đường(?:\s+trước\s*nhà)?|mặt\s*đường)?\s*"
    r"\d+(?:[.,]\d+)?\s*(?:m|mét)\b"
)
PAT_DV_RULES = [
    (
        "hem_hxh_ngo",
        re.compile(
            r"(?:hẻm\s*(?:xe\s*hơi|xe\s*tải|ô\s*tô|oto|nhựa|"
            r"bê\s*tông|betong|bt|thông|hông|trước\s*nhà|rộng|lớn)?|"
            r"\b(?:hxh|ngõ)\b)\s*"
            r"(?:rộng|hơn|khoảng|tầm|trên|tới|gần)?\s*[:=]?\s*"
            r"(\d+(?:[.,]\d+)?)\s*(?:m|mét)\b"
        ),
    ),
    (
        "duong_lo_gioi",
        re.compile(
            r"(?:đường\s*(?:trước\s*nhà|nhựa|bê\s*tông|betong|"
            r"đôi|chính|lớn|rộng|hông|sá|mặt\s*tiền)?|lộ\s*giới|\blg\b)\s*"
            r"(?:rộng|hơn|khoảng|tầm|trên|tới|gần)?\s*[:=]?\s*"
            r"(\d+(?:[.,]\d+)?)\s*(?:m|mét)\b"
        ),
    ),
    (
        "duong_ten_rong",
        re.compile(
            r"\bđường\s+(?:[^,.\d\n]{1,25}\s+)?rộng\s*"
            r"(?:khoảng|tầm|hơn|trên)?\s*(\d+(?:[.,]\d+)?)\s*(?:m|mét)\b"
        ),
    ),
]

PAT_TANG_RULES = [
    (
        "tret_n_lau",
        re.compile(r"(?:1\s*)?trệt\s*(?:\+|và|,|\s)*(\d+)\s*lầu\b"),
    ),
    (
        "tret_n_lau_viet_tat",
        re.compile(r"\b1\s*t\s*[+,]?\s*(\d+)\s*l\b"),
    ),
    (
        "tret_lau_don",
        re.compile(r"\b(?:1\s*)?trệt\s*(?:\+|và|,)?\s*(?:1\s*)?lầu\b"),
    ),
    ("n_tang", re.compile(r"\b(\d+)\s*tầng\b")),
    ("n_lau", re.compile(r"\b(\d+)\s*lầu\b")),
    ("n_tam", re.compile(r"\b(\d+(?:[.,]5)?)\s*tấm\b")),
    ("cap_4_nha_tret", re.compile(r"\b(?:cấp\s*4|nhà\s*trệt)\b")),
]

PAT_PN_RULES = [
    (
        "pn_phong_ngu",
        re.compile(r"\b(\d+)\s*(?:pn|p\.?\s*ngủ|ph[oò]ng\s*ngủ|ngủ)\b"),
    ),
    (
        "phong_chdv_tong",
        re.compile(
            r"\b(\d+)\s*ph[oò]ng(?!\s*(?:tắm|vệ\s*sinh|khách|bếp|thờ|"
            r"ăn|giặt|kho|học|làm\s*việc|sinh\s*hoạt|karaoke|xông|máy))\b"
        ),
    ),
]

PAT_WC_RULES = [
    ("wc_toilet", re.compile(r"\b(\d+)\s*(?:wc|toilet|tolet)\b")),
    (
        "ve_sinh_phong_tam",
        re.compile(
            r"\b(\d+)\s*(?:nhà\s*vệ\s*sinh|phòng\s*vệ\s*sinh|"
            r"p\.?\s*vệ\s*sinh|vệ\s*sinh|phòng\s*tắm|nvs|vs)\b"
        ),
    ),
]


def _parse_decimal_vn(val):
    """Chuyển chuỗi số thập phân (dấu phẩy hoặc chấm) sang float."""
    try:
        return float(str(val).strip().replace(",", "."))
    except ValueError:
        return np.nan


def trich_xuat_mat_tien_text(text, area):
    """Trích xuất bề ngang mặt tiền (m) từ Tiêu đề/Mô tả."""
    cleaned = PAT_TRAP_MT.sub(" ", text)
    m_kw = PAT_MT_KW.search(cleaned)
    if m_kw:
        v = _parse_decimal_vn(m_kw.group(1))
        if 2.0 <= v <= 62.0:
            return v, "kw_mat_tien_ngang", m_kw.group(0).strip()
    for m_dim in PAT_MT_DIM.finditer(cleaned):
        a = _parse_decimal_vn(m_dim.group(1))
        b = _parse_decimal_vn(m_dim.group(2))
        if 2.0 <= a <= 62.0 and 4.0 <= b <= 150.0:
            ratio = (a * b) / max(area, 1.0)
            if 0.35 <= ratio <= 2.8:
                return a, "dim_nx_d", m_dim.group(0).strip()
    m_rg = PAT_MT_RONG.search(cleaned)
    if m_rg:
        v = _parse_decimal_vn(m_rg.group(1))
        if 2.0 <= v <= 62.0:
            return v, "kw_rong", m_rg.group(0).strip()
    return np.nan, None, None


def trich_xuat_duong_vao_text(text):
    """Trích xuất độ rộng đường/hẻm (m) từ Tiêu đề/Mô tả."""
    cleaned = PAT_TRAP_DV.sub(" ", text)
    for rule_name, pat in PAT_DV_RULES:
        m = pat.search(cleaned)
        if m:
            v = _parse_decimal_vn(m.group(1))
            if 1.0 <= v <= 62.0:
                return v, rule_name, m.group(0).strip()
    return np.nan, None, None


def trich_xuat_so_tang_text(text):
    """Trích xuất số tầng từ Tiêu đề/Mô tả (trệt + N lầu, tầng, cấp 4)."""
    for rule_name, pat in PAT_TANG_RULES:
        m = pat.search(text)
        if not m:
            continue
        if rule_name in ("tret_n_lau", "tret_n_lau_viet_tat", "n_lau"):
            v = int(m.group(1)) + 1
        elif rule_name == "tret_lau_don":
            v = 2
        elif rule_name == "n_tang":
            v = int(m.group(1))
        elif rule_name == "n_tam":
            v = math.ceil(_parse_decimal_vn(m.group(1)))
        else:
            v = 1
        if 1 <= v <= 15:
            return float(v), rule_name, m.group(0).strip()
    return np.nan, None, None


def _trich_xuat_dem_text(text, rules, max_val=70):
    """Trích xuất số lượng phòng ngủ hoặc WC theo danh sách rule."""
    for rule_name, pat in rules:
        m = pat.search(text)
        if m:
            v = int(m.group(1))
            if 1 <= v <= max_val:
                return float(v), rule_name, m.group(0).strip()
    return np.nan, None, None


def trich_xuat_so_pn_text(text):
    """Trích xuất số phòng ngủ từ Tiêu đề/Mô tả."""
    return _trich_xuat_dem_text(text, PAT_PN_RULES)


def trich_xuat_so_wc_text(text):
    """Trích xuất số WC/phòng tắm từ Tiêu đề/Mô tả."""
    return _trich_xuat_dem_text(text, PAT_WC_RULES)


def khoi_phuc_missing_tu_van_ban(df_in):
    """Khôi phục giá trị thiếu thật ở 5 cột số bằng regex từ văn bản."""
    df = df_in.copy()
    texts = (
        df["Tiêu đề"].fillna("") + " | " + df["Mô tả"].fillna("")
    ).str.lower()

    mask_mt = df["mat_tien_m"].isna()
    df.loc[mask_mt, "mat_tien_m"] = [
        trich_xuat_mat_tien_text(texts.at[i], df.at[i, "dien_tich_m2"])[0]
        for i in df.index[mask_mt]
    ]

    extractors = [
        ("duong_vao_m", trich_xuat_duong_vao_text),
        ("so_tang", trich_xuat_so_tang_text),
        ("so_phong_ngu", trich_xuat_so_pn_text),
        ("so_wc", trich_xuat_so_wc_text),
    ]
    for col, fn in extractors:
        mask = df[col].isna()
        df.loc[mask, col] = [fn(texts.at[i])[0] for i in df.index[mask]]

    return df


def tao_co_missing_va_encode(df_step2):
    """Bước 3: Tạo cờ missing gốc, khôi phục text và Encode."""
    df = df_step2.copy()

    # Bước 3.1: Tạo cờ dữ liệu bị thiếu (_missing) từ form gốc
    cot_so_thieu = [
        "mat_tien_m", "duong_vao_m", "so_phong_ngu", "so_wc", "so_tang"
    ]
    for col in cot_so_thieu:
        df[f"{col}_missing"] = df[col].isna().astype(int)

    df["phap_ly_missing"] = df["Pháp lý"].isna().astype(int)
    df["noi_that_missing"] = (
        df["Nội thất"].isna() | (df["noi_that_nhom"] == "Chưa rõ")
    ).astype(int)

    # Bước 3.2: Khôi phục giá trị thật bị thiếu từ Tiêu đề & Mô tả
    df = khoi_phuc_missing_tu_van_ban(df)

    # Bước 3.3: Chuẩn hóa NFC cho Loại tin và dùng OrdinalEncoder
    df["loai_tin_chuan"] = df["Loại tin"].apply(
        lambda x: chuan_hoa_chuoi_nfc(x) if pd.notna(x) else "Tin thường"
    )
    ord_loai_tin = [
        ["Tin thường", "Tin VIP Bạc", "Tin VIP Vàng", "Tin VIP Kim Cương"]
    ]
    ord_enc = OrdinalEncoder(categories=ord_loai_tin)
    df["loai_tin_ord"] = ord_enc.fit_transform(
        df[["loai_tin_chuan"]]
    ).astype(int)

    # Bước 3.4: One-Hot Encoding (chừa quan_huyen lại sau EDA)
    cot_ohe = ["loai_bds", "phap_ly_nhom", "noi_that_nhom"]
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    ct = ColumnTransformer(
        transformers=[("ohe", ohe, cot_ohe)],
        remainder="drop",
    )
    x_one_hot = ct.fit_transform(df[cot_ohe])
    feature_names = ct.named_transformers_["ohe"].get_feature_names_out(
        cot_ohe
    )
    df_one_hot = pd.DataFrame(
        x_one_hot,
        columns=feature_names,
        index=df.index,
    )
    df = pd.concat([df, df_one_hot], axis=1)

    return df


def run_eda_clean_pipeline(
    raw_path=None,
    out_path=None,
):
    """Chạy tiền xử lý EDA từ raw và xuất bản sạch chưa điền khuyết."""
    repo_root = Path(__file__).resolve().parents[1]
    if raw_path is None:
        raw_path = repo_root / "data" / "raw" / "raw_listings.csv"
    if out_path is None:
        out_path = (
            repo_root / "data" / "processed" / "data_clean_notImpute.csv"
        )

    df_raw = pd.read_csv(raw_path, encoding="utf-8-sig")
    df_step1 = tien_xu_ly_buoc_1(df_raw)
    df_step2 = tien_xu_ly_buoc_2(df_step1)
    df_not_impute = tao_co_missing_va_encode(df_step2)
    df_not_impute.to_csv(out_path, index=False, encoding="utf-8-sig")
    return df_raw, df_step1, df_step2, df_not_impute


if __name__ == "__main__":
    df_raw, df_step1, df_step2, df_not_impute = run_eda_clean_pipeline()

    print("Kích thước ban đầu (raw):", df_raw.shape)
    print(
        "Kích thước sau Bước 1 (lọc lỗi & chuẩn hóa giá/quận):",
        df_step1.shape,
    )
    print(
        "Kích thước sau Bước 2 (tách số, nhóm chữ, sửa tọa độ):",
        df_step2.shape,
    )
    print(
        "Kích thước data_clean_notImpute (cho EDA, chưa impute):",
        df_not_impute.shape,
    )
    cot_chinh = [
        "gia_ty", "dien_tich_m2", "mat_tien_m", "duong_vao_m",
        "so_phong_ngu", "so_wc", "so_tang", "Latitude", "Longitude",
        "quan_huyen", "loai_bds", "phap_ly_nhom", "noi_that_nhom",
        "loai_tin_ord",
    ]
    print("\nMissing thật còn lại trên data_clean_notImpute:")
    print(df_not_impute[cot_chinh].isna().sum())
    ohe_cols = [
        c for c in df_not_impute.columns
        if c.startswith(("loai_bds_", "phap_ly_nhom_", "noi_that_nhom_"))
    ]
    print("\nSố cột One-Hot đã tạo:", len(ohe_cols))
    print("Phân bố loai_tin_ord:")
    print(df_not_impute["loai_tin_ord"].value_counts().sort_index())
    print("\nPhân bố loai_bds:")
    print(df_not_impute["loai_bds"].value_counts())
    print("\nPhân bố phap_ly_nhom:")
    print(df_not_impute["phap_ly_nhom"].value_counts())
    print("\nPhân bố noi_that_nhom:")
    print(df_not_impute["noi_that_nhom"].value_counts())
