import io
import pandas as pd
import streamlit as st

import core
from core import (FEATURE_COLS, MAJOR_COLS, TRACE_COLS, MIN_MAJOR, MIN_TRACE,
                  MODEL_NAMES, REFERENCE_PATH, ZERO_REPLACE)

st.set_page_config(page_title="Fluorine Prediction", layout="wide")

@st.cache_data(show_spinner=False)
def get_reference():
    return core.load_reference_data(REFERENCE_PATH)


@st.cache_resource(show_spinner=False)
def get_artifacts():
    return core.load_models()


def read_uploaded(file) -> pd.DataFrame:
    name = file.name.lower()
    if name.endswith(".csv"):
        try:
            return pd.read_csv(file, encoding="utf-8")
        except UnicodeDecodeError:
            file.seek(0)
            return pd.read_csv(file, encoding="gbk")
    return pd.read_excel(file)


def excel_bytes(sheets: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    return buf.getvalue()


with st.sidebar:
    st.header("Instructions")
    st.markdown(
        f"""
        1. Upload an Excel or CSV file containing the **25 feature columns**:
           - **Major elements (10)** — unit: **wt%**:
             {"、".join(MAJOR_COLS)}
           - **Trace elements (15)** — unit: **ppm**:
             {"、".join(TRACE_COLS)}
           - Fe must be reported as **FeO** in wt%.

        2. Validation (per row):
           - valid major elements ≥ **{MIN_MAJOR}**
           - valid trace elements ≥ **{MIN_TRACE}**

        3. Eligible rows:
           - predicted with **SVR / RandomForest / XGBoost / LightGBM**
        """
    )

    st.divider()
    template = pd.DataFrame(columns=FEATURE_COLS)
    st.download_button(
        "Download input template",
        data=excel_bytes({"Template": template}),
        file_name="prediction_input_template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    with st.expander("Required columns"):
        cols_table = pd.DataFrame({
            "Column": FEATURE_COLS,
            "Type": ["Major"] * len(MAJOR_COLS) + ["Trace"] * len(TRACE_COLS),
            "Unit": ["wt%"] * len(MAJOR_COLS) + ["ppm"] * len(TRACE_COLS),
        })
        st.dataframe(cols_table, hide_index=True, use_container_width=True)


st.title("Fluorine (F) Prediction")
st.info(
    "**Important:** Please report Fe as **FeO** (wt%). "
    "Major elements are in **wt%**; trace elements are in **ppm**. "
    "The 25 required feature columns are: "
    + ", ".join(FEATURE_COLS) + "."
)
st.caption("Upload data with the 25 geochemical feature columns to validate, "
           "impute missing values, and predict F (wt%).")

try:
    scaler, models = get_artifacts()
except Exception as e:
    st.error(f"Failed to load exported models from 7-模型: {e}")
    st.stop()

uploaded = st.file_uploader("Upload data for prediction", type=["xlsx", "xls", "csv"])

if uploaded is None:
    st.info("Please upload a file. You can download the input template from the sidebar.")
    st.stop()

try:
    raw = read_uploaded(uploaded)
except Exception as e:
    st.error(f"Failed to read file: {e}")
    st.stop()

if raw.empty:
    st.error("The uploaded file is empty.")
    st.stop()

st.subheader("1. Data preview")
st.dataframe(raw.head(10), use_container_width=True)
st.caption(f"{len(raw)} rows, {len(raw.columns)} columns.")

X, missing_cols, extra_cols = core.extract_features(raw)
if missing_cols:
    st.error(" Input data does not match the model features. "
             "Missing required column(s):\n\n" + ", ".join(missing_cols))
    st.stop()

if extra_cols:
    st.warning("These columns are not model features and were ignored: "
               + ", ".join(map(str, extra_cols)))

non_numeric = core.count_non_numeric(raw)
if non_numeric:
    st.warning("Non-numeric values found and treated as missing: "
               + ", ".join(f"{k} ({v})" for k, v in non_numeric.items()))

st.subheader("2. Data completeness check")
report, ok_mask = core.check_rows(X)
valid_idx = X.index[ok_mask]
invalid_idx = X.index[~ok_mask]

c1, c2, c3 = st.columns(3)
c1.metric("Total rows", len(X))
c2.metric("Eligible for prediction", len(valid_idx))
c3.metric("Not eligible", len(invalid_idx))

if len(invalid_idx):
    st.warning(
        f"{len(invalid_idx)} row(s) do not meet the requirement: "
        "**Too many missing values; prediction not recommended**. "
        "These rows are excluded from prediction."
    )
    bad_table = report.loc[invalid_idx][
        ["Major elements (valid count)", "Trace elements (valid count)", "Conclusion"]].copy()
    bad_table.insert(0, "Original row #", bad_table.index + 1)
    st.dataframe(bad_table, use_container_width=True, hide_index=True)

if len(valid_idx) == 0:
    st.error("Too many missing values; prediction not recommended.")
    st.stop()

with st.expander("Show completeness details for all rows"):
    detail = report.copy()
    detail.insert(0, "Original row #", detail.index + 1)
    st.dataframe(detail, use_container_width=True, hide_index=True)

neg_cells = core.find_negative_cells(X.loc[valid_idx])
if neg_cells:
    st.warning(
        "Negative value(s) found in eligible rows and will be replaced by "
        f"{ZERO_REPLACE} just like zero values: "
        + ", ".join(f"{k} ({v})" for k, v in neg_cells.items())
        + ". Please verify these values in the source data."
    )

st.subheader("3. Missing value imputation")
try:
    with st.spinner(f"Imputing missing values (0/negative → {ZERO_REPLACE}, MICE-KNN 5 runs)..."):
        reference = get_reference()
        filled, fill_report = core.fill_missing(X.loc[valid_idx], reference)
except ValueError as e:
    st.error(f"Imputation failed: {e}")
    st.stop()

fill_report = fill_report.copy()
fill_report.insert(0, "Original row #", valid_idx + 1)
st.success(
    f"Processed {len(valid_idx)} row(s). Zero values were replaced by {ZERO_REPLACE}; "
    "remaining missing values were imputed by MICE-KNN."
)
st.dataframe(fill_report, use_container_width=True, hide_index=True)

with st.expander("Show imputed feature data"):
    show = filled.copy()
    show.insert(0, "Original row #", valid_idx + 1)
    st.dataframe(show, use_container_width=True, hide_index=True)


st.subheader("4. Prediction results — F (wt%)")
try:
    with st.spinner("Running models..."):
        pred = core.predict(filled, scaler, models)
except ValueError as e:
    st.error(f"Prediction failed: {e}")
    st.stop()

result = pd.DataFrame({"Original row #": valid_idx + 1})
result = pd.concat([result, pred.reset_index(drop=True)], axis=1)
st.dataframe(result, use_container_width=True, hide_index=True)
st.caption("Ensemble = mean of the four model predictions (SVR, RandomForest, XGBoost, LightGBM).")

filled_out = filled.copy()
filled_out.insert(0, "Original row #", valid_idx + 1)
file_bytes = excel_bytes({"Prediction": result, "Imputed features": filled_out})
st.download_button(
    "Download prediction results (Excel)",
    data=file_bytes,
    file_name="prediction_F_results.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
