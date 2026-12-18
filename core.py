import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.neighbors import KNeighborsRegressor

APP_DIR = Path(__file__).resolve().parent
REFERENCE_PATH = APP_DIR / "DATA_Reference.xlsx"         
MODELS_DIR = APP_DIR        

TARGET_COL = "F(wt%)"

MAJOR_COLS = ["SiO2", "TiO2", "Al2O3", "FeOT", "MnO",
              "MgO", "CaO", "Na2O", "K2O", "P2O5"]
TRACE_COLS = ["Rb", "Sr", "Y", "Zr", "Nb", "Ba", "La", "Ce",
              "Nd", "Sm", "Eu", "Gd", "Dy", "Er", "Yb"]
FEATURE_COLS = MAJOR_COLS + TRACE_COLS

MIN_MAJOR = 5     
MIN_TRACE = 8   
ZERO_REPLACE = 0.005

MODEL_FILES = {
    "SVR": "SVR_model.joblib",
    "RandomForest": "RandomForest_model.joblib",
    "XGBoost": "XGBoost_model.joblib",
    "LightGBM": "LightGBM_model.joblib",
}
MODEL_NAMES = list(MODEL_FILES.keys())


def load_reference_data(path: Path = REFERENCE_PATH) -> pd.DataFrame:
    df = pd.read_excel(path)
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Reference data is missing feature columns: {missing}")
    return df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce").copy()


def load_models(models_dir: Path = MODELS_DIR):
    models = {}
    scaler = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, fname in MODEL_FILES.items():
            path = models_dir / fname
            if not path.exists():
                raise FileNotFoundError(f"Model file not found: {path}")
            bundle = joblib.load(path)
            model = bundle["model"]
            if scaler is None:
                scaler = bundle["scaler"]
            for est in getattr(model, "estimators_", []):
                if hasattr(est, "tree_") and not hasattr(est, "monotonic_cst"):
                    est.monotonic_cst = None
            models[name] = model
    return scaler, models


def extract_features(df: pd.DataFrame):
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    extra = [c for c in df.columns if c not in FEATURE_COLS]
    if missing:
        return pd.DataFrame(), missing, extra
    X = df[FEATURE_COLS].copy()
    for c in FEATURE_COLS:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    return X, missing, extra


def count_non_numeric(df: pd.DataFrame) -> dict:
    result = {}
    for c in FEATURE_COLS:
        if c in df.columns:
            cnt = int((df[c].notna() & pd.to_numeric(df[c], errors="coerce").isna()).sum())
            if cnt:
                result[c] = cnt
    return result


def check_rows(X: pd.DataFrame):
    n_major = X[MAJOR_COLS].notna().sum(axis=1)
    n_trace = X[TRACE_COLS].notna().sum(axis=1)
    ok = (n_major >= MIN_MAJOR) & (n_trace >= MIN_TRACE)

    report = pd.DataFrame({
        "Major elements (valid count)": n_major,
        "Trace elements (valid count)": n_trace,
        "Meets requirement": np.where(ok, "Yes", "No"),
        "Conclusion": np.where(ok, "Eligible for prediction",
                               "Too many missing values; prediction not recommended"),
    })
    report.index = X.index
    return report, ok


def fill_missing(X_valid: pd.DataFrame,
                 reference: pd.DataFrame,
                 n_runs: int = 5,
                 max_iter: int = 20):
    B = X_valid[FEATURE_COLS].copy()
    na_mask = B.isna()
    nonpos_mask = (B <= 0)
    B = B.mask(nonpos_mask, ZERO_REPLACE)

    report = pd.DataFrame({
        "Original missing count": na_mask.sum(axis=1).values,
        "Original zero/negative count": nonpos_mask.sum(axis=1).values,
    }, index=B.index)

    if na_mask.sum().sum() == 0:
        report["Imputed by MICE"] = 0
        filled = B.reset_index(drop=True)
    else:
        combined = pd.concat([reference[FEATURE_COLS], B[FEATURE_COLS]],
                             axis=0, ignore_index=True)
        imputations = [
            IterativeImputer(
                estimator=KNeighborsRegressor(),
                max_iter=max_iter,
                initial_strategy="median",
                random_state=i,
            ).fit_transform(combined)
            for i in range(n_runs)
        ]
        combined_imputed = np.mean(imputations, axis=0)
        filled = pd.DataFrame(combined_imputed, columns=FEATURE_COLS)
        filled = filled.iloc[len(reference):].reset_index(drop=True)
        report["Imputed by MICE"] = na_mask.sum(axis=1).values

    if filled.isna().any().any() or (filled <= 0).any().any():
        bad_cols = [
            c for c in FEATURE_COLS
            if filled[c].isna().any() or (filled[c] <= 0).any()
        ]
        raise ValueError(
            "Imputation did not produce valid positive values in column(s): "
            + ", ".join(bad_cols)
            + ". Please check the uploaded data for non-numeric or invalid values."
        )
    return filled, report


def find_negative_cells(X: pd.DataFrame) -> dict:
    neg = (X[FEATURE_COLS] < 0).sum()
    return {c: int(v) for c, v in neg.items() if v > 0}


def predict(filled: pd.DataFrame, scaler, models: dict) -> pd.DataFrame:
    vals = filled[FEATURE_COLS].to_numpy(dtype=float)
    if not np.isfinite(vals).all() or (vals <= 0).any():
        raise ValueError(
            "Cannot apply log10: filled data contains NaN, infinity, or "
            "non-positive values."
        )
    logD = np.log10(vals)
    standardD = scaler.transform(logD)
    out = pd.DataFrame(index=filled.index)
    preds = []
    for name in MODEL_NAMES:
        p = np.clip(models[name].predict(standardD), 0.0, None)
        out[name] = p
        preds.append(p)
    out["Ensemble"] = np.mean(preds, axis=0)
    return out
