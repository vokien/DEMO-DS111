"""Điền khuyết đa biến bằng IterativeImputer trên không gian log1p."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

TARGET_IMPUTE_COLS = [
    "mat_tien_m",
    "duong_vao_m",
    "so_phong_ngu",
    "so_wc",
    "so_tang",
]
LOG_TRANSFORM_COLS = [
    "dien_tich_m2",
    "mat_tien_m",
    "duong_vao_m",
    "so_phong_ngu",
    "so_wc",
    "so_tang",
]
BDS_OHE_COLS = [
    "loai_bds_Biệt thự liền kề",
    "loai_bds_Nhà mặt phố",
    "loai_bds_Nhà riêng",
    "loai_bds_Shophouse",
]
ITER_FEATURE_COLS = [
    "dien_tich_m2",
    "mat_tien_m",
    "duong_vao_m",
    "so_phong_ngu",
    "so_wc",
    "so_tang",
    "Latitude",
    "Longitude",
    *BDS_OHE_COLS,
]
MNAR_FLAG_MAP = {
    "duong_vao_m": "is_na_duong_vao",
    "so_phong_ngu": "is_na_so_phong_ngu",
}
INT_IMPUTE_COLS = {"so_phong_ngu", "so_wc", "so_tang"}
PHYSICAL_BOUNDS = {
    "mat_tien_m": (2.0, 62.0),
    "duong_vao_m": (1.0, 62.0),
    "so_phong_ngu": (1.0, 70.0),
    "so_wc": (1.0, 70.0),
    "so_tang": (1.0, 14.0),
}


def _prepare_log_matrix(df, feature_cols, log_cols):
    """Tạo ma trận đầu vào dạng float và biến đổi log1p các cột lệch."""
    x_mat = pd.DataFrame(index=df.index)
    for col in feature_cols:
        if col in df.columns:
            x_mat[col] = df[col].astype(float)
        elif col.startswith("loai_bds_") and "loai_bds" in df.columns:
            bds_name = col.removeprefix("loai_bds_")
            x_mat[col] = (df["loai_bds"] == bds_name).astype(float)
        else:
            raise KeyError(f"Thiếu cột bắt buộc cho Imputer: {col}")

    for col in log_cols:
        x_mat[col] = np.log1p(x_mat[col])
    return x_mat


def fit_iterative_imputer(
    df_train,
    max_iter=25,
    random_state=42,
    bounds=None,
):
    """Huấn luyện IterativeImputer (BayesianRidge) trên tập Train."""
    x_train_log = _prepare_log_matrix(
        df_train, ITER_FEATURE_COLS, LOG_TRANSFORM_COLS
    )
    imputer = IterativeImputer(
        estimator=BayesianRidge(),
        max_iter=max_iter,
        random_state=random_state,
    )
    imputer.fit(x_train_log)
    return {
        "imputer": imputer,
        "feature_cols": list(ITER_FEATURE_COLS),
        "log_cols": list(LOG_TRANSFORM_COLS),
        "bounds": dict(PHYSICAL_BOUNDS if bounds is None else bounds),
    }


def transform_iterative_imputer(df, fitted, add_flags=True):
    """Áp dụng bộ IterativeImputer đã huấn luyện lên bản sao dữ liệu."""
    df_out = df.copy()

    # Bước 1: Ghi nhận 2 cờ thiếu hậu regex (giữ tín hiệu MNAR)
    if add_flags:
        for src_col, flag_col in MNAR_FLAG_MAP.items():
            df_out[flag_col] = df_out[src_col].isna().astype(int)

    # Bước 2: Biến đổi log1p và suy luận các ô khuyết
    x_log = _prepare_log_matrix(
        df_out, fitted["feature_cols"], fitted["log_cols"]
    )
    x_imp = pd.DataFrame(
        fitted["imputer"].transform(x_log),
        columns=fitted["feature_cols"],
        index=df_out.index,
    )

    # Bước 3: Nghịch đảo expm1, chặn biên vật lý và làm tròn biến đếm
    bounds = fitted["bounds"]
    for col in TARGET_IMPUTE_COLS:
        na_mask = df_out[col].isna()
        if not na_mask.any():
            continue
        raw_pred = np.expm1(np.clip(x_imp.loc[na_mask, col], 0.0, None))
        low, high = bounds[col]
        clipped = np.clip(raw_pred, low, high)
        if col in INT_IMPUTE_COLS:
            df_out.loc[na_mask, col] = np.rint(clipped)
        else:
            df_out.loc[na_mask, col] = np.round(clipped, 2)

    return df_out
