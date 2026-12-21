"""Tiện ích nạp 5 mô hình chốt (kaggle_final) và suy luận hàng loạt."""

from collections import UserList
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn.compose._column_transformer as _sklearn_ct
from xgboost import XGBRegressor
from xgboost.core import XGBoostError

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
MODEL_ORDER = ("LGBM_Tweedie", "XGB", "OLS", "Poly", "Simple")
SUPPORTED_DISTRICTS = (
    "Huyện Bình Chánh",
    "Huyện Cần Giờ",
    "Huyện Củ Chi",
    "Huyện Hóc Môn",
    "Huyện Nhà Bè",
    "Quận 1",
    "Quận 2",
    "Quận 3",
    "Quận 4",
    "Quận 5",
    "Quận 6",
    "Quận 7",
    "Quận 8",
    "Quận 9",
    "Quận 10",
    "Quận 11",
    "Quận 12",
    "Quận Bình Thạnh",
    "Quận Bình Tân",
    "Quận Gò Vấp",
    "Quận Phú Nhuận",
    "Quận Thủ Đức",
    "Quận Tân Bình",
    "Quận Tân Phú",
)
SUPPORTED_TYPES = (
    "Nhà riêng",
    "Nhà mặt phố",
    "Biệt thự liền kề",
    "Shophouse",
)


def _apply_sklearn_shims() -> None:
    """Bổ sung shim tương thích khi nạp artifact sklearn 1.6 ở bản mới hơn."""
    if not hasattr(_sklearn_ct, "_RemainderColsList"):
        class _RemainderColsList(UserList):
            """Giữ tương thích ngược ColumnTransformer._RemainderColsList."""

        _sklearn_ct._RemainderColsList = _RemainderColsList


def _patch_imputer(prep: dict) -> None:
    """Bổ sung _fill_dtype cho SimpleImputer khi chạy sklearn >= 1.7."""
    init_imp = prep["imputer"]["imputer"].initial_imputer_
    if not hasattr(init_imp, "_fill_dtype") and hasattr(
        init_imp, "_fit_dtype"
    ):
        init_imp._fill_dtype = init_imp._fit_dtype


def _ensure_models_on_path():
    """Đảm bảo import đúng các module nội bộ trong thư mục models/."""
    m_str = str(MODELS_DIR)
    if m_str not in sys.path:
        sys.path.insert(0, m_str)
    import engine as kf_engine  # noqa: E402

    return kf_engine


def _load_or_fit_xgb(kf_engine, prep: dict, registry: dict):
    """Nạp XGB.joblib; tự fallback sang UBJSON portable hoặc fit lại từ rows."""
    xgb_cols = list(registry["models"]["XGB"]["columns"])
    portable_path = MODELS_DIR / "XGB_portable.ubj"
    try:
        return joblib.load(MODELS_DIR / "XGB.joblib")
    except XGBoostError:
        pass

    if portable_path.exists():
        reg = XGBRegressor()
        reg.load_model(str(portable_path))
        return ("XGB", xgb_cols, reg)

    rows = pd.read_csv(MODELS_DIR / "rows.csv", encoding="utf-8-sig")
    fs_all = kf_engine.features(rows, prep, train=True)
    x_train = fs_all["FS4"][xgb_cols]
    bundle = kf_engine.fit_model("XGB", x_train, rows[kf_engine.Y])
    bundle[2].save_model(str(portable_path))
    return bundle


def load_artifacts() -> dict:
    """Nạp preprocessor, reference stats và đủ 5 mô hình chốt."""
    _apply_sklearn_shims()
    kf_engine = _ensure_models_on_path()

    registry = json.loads(
        (MODELS_DIR / "model_registry.json").read_text(encoding="utf-8")
    )
    prep, ref = joblib.load(MODELS_DIR / "preprocessing.joblib")
    _patch_imputer(prep)

    models = {}
    for name in MODEL_ORDER:
        if name == "XGB":
            models[name] = _load_or_fit_xgb(kf_engine, prep, registry)
        else:
            models[name] = joblib.load(
                MODELS_DIR / registry["models"][name]["path"]
            )

    return {
        "engine": kf_engine,
        "registry": registry,
        "prep": prep,
        "ref": ref,
        "models": models,
    }


def predict_batch(df_rows: pd.DataFrame, artifacts: dict) -> list[list[float]]:
    """Dự đoán đồng thời 5 mô hình cho DataFrame tin bất động sản sạch."""
    if df_rows.empty:
        return []

    kf = artifacts["engine"]
    registry = artifacts["registry"]
    prep = artifacts["prep"]
    ref = artifacts["ref"]
    models = artifacts["models"]

    valid_qhs = set(registry["levels"]["quan_huyen"])
    valid_types = set(registry["levels"]["loai_bds"])
    default_qh = str(ref["modes"]["quan_huyen"])
    default_bds = str(ref["modes"]["loai_bds"])

    u = pd.DataFrame(index=df_rows.index)
    u["dien_tich_m2"] = (
        pd.to_numeric(df_rows["dien_tich_m2"], errors="coerce")
        .fillna(90.0)
        .clip(lower=1.0)
    )
    u["quan_huyen"] = df_rows["quan_huyen"].apply(
        lambda v: v if v in valid_qhs else default_qh
    )
    u["loai_bds"] = df_rows["loai_bds"].apply(
        lambda v: v if v in valid_types else default_bds
    )

    for col in kf.FIELDS:
        if col in df_rows.columns:
            vals = pd.to_numeric(df_rows[col], errors="coerce")
            u[col] = vals.where(vals > 0, np.nan)

    if {"Latitude", "Longitude"} <= set(df_rows.columns):
        lat = pd.to_numeric(df_rows["Latitude"], errors="coerce")
        lon = pd.to_numeric(df_rows["Longitude"], errors="coerce")
        ok_gps = lat.between(9.5, 11.6) & lon.between(106.0, 107.6)
        u["Latitude"] = np.where(ok_gps, lat, ref["near"]["Latitude"].median()
                                 if "Latitude" in ref["near"] else 10.7725)
        u["Longitude"] = np.where(ok_gps, lon, ref["near"]["Longitude"].median()
                                  if "Longitude" in ref["near"] else 106.6980)

    for tcol in ("Địa chỉ", "Tiêu đề", "Mô tả"):
        if tcol in df_rows.columns:
            u[tcol] = df_rows[tcol].fillna("").astype(str)

    expanded = kf.expand(u, ref)
    fs_dict = kf.features(expanded, prep)

    preds_by_model = {}
    for m_name in MODEL_ORDER:
        fs_key = registry["models"][m_name]["fs"]
        raw_pred = kf.infer(models[m_name], fs_dict[fs_key])
        preds_by_model[m_name] = np.round(raw_pred.astype(float), 2)

    out = []
    for i in range(len(df_rows)):
        out.append([float(preds_by_model[m][i]) for m in MODEL_ORDER])
    return out
