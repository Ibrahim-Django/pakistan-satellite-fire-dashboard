"""
Data loading, cleaning, preprocessing, and dynamic filtering module
for the Pakistan Satellite Active Fire & Thermal Anomaly Dashboard (NASA FIRMS MODIS).

Built to be extensible: if another CSV dataset with additional columns is dropped
into the `data/` folder, core cleaning and dynamic column discovery adapt automatically.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Default dataset path (original NASA FIRMS filename preserved inside data/)
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_DATASET_NAME = "modis_2025_Pakistan.csv"

# Official NASA FIRMS MODIS type mapping
FIRMS_TYPE_MAP = {
    0: "Presumed Vegetation Fire",
    1: "Active Volcano",
    2: "Other Static Land Source",
    3: "Offshore Detection",
}

DAYNIGHT_MAP = {
    "D": "Daytime Pass",
    "N": "Nighttime Pass",
}

SEASON_MAP = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Pre-Monsoon Summer",
    6: "Pre-Monsoon Summer",
    7: "Monsoon",
    8: "Monsoon",
    9: "Monsoon",
    10: "Post-Monsoon (Smog)",
    11: "Post-Monsoon (Smog)",
}


def discover_csv_files(data_dir: Path = DATA_DIR) -> List[Path]:
    """Return all CSV files found in the data directory, prioritizing the default dataset."""
    if not data_dir.exists():
        return []
    files = sorted(data_dir.glob("*.csv"))
    files.sort(key=lambda p: (0 if p.name == DEFAULT_DATASET_NAME else 1, p.name.lower()))
    return files


def classify_pakistan_region(lat: pd.Series, lon: pd.Series) -> pd.Series:
    """
    Classify satellite coordinates (lat, lon) into approximate Pakistani
    administrative regions using geographic bounding rules.
    """
    conditions = [
        # Gilgit-Baltistan & Azad Jammu & Kashmir (far north / northeast)
        (lat >= 34.5) & (lon >= 73.2),
        # Islamabad / Potohar Plateau
        (lat >= 33.2) & (lat < 34.2) & (lon >= 72.3) & (lon <= 73.6),
        # Khyber Pakhtunkhwa (northwest)
        (lat >= 31.4) & (lon < 73.2) & (lon >= 69.2),
        # Sindh (southeast / lower Indus basin)
        (lat < 28.4) & (lon >= 66.8),
        # Balochistan (southwest / west)
        (lat < 31.6) & (lon < 69.6),
        # Punjab (central & eastern plains)
        (lat >= 28.0) & (lat < 34.2) & (lon >= 69.6),
    ]
    choices = [
        "Gilgit-Baltistan & AJK",
        "Islamabad / Potohar",
        "Khyber Pakhtunkhwa",
        "Sindh",
        "Balochistan",
        "Punjab",
    ]
    return pd.Series(
        np.select(conditions, choices, default="Other / Border Zone"),
        index=lat.index,
        dtype="object",
    )


def load_and_clean_data(csv_path: Path | str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load a raw CSV dataset and perform transparent Pandas data cleaning & feature
    engineering. Returns `(clean_df, cleaning_report)`.
    """
    csv_path = Path(csv_path)
    raw_df = pd.read_csv(csv_path)

    report: Dict[str, Any] = {
        "file_name": csv_path.name,
        "raw_rows": int(len(raw_df)),
        "raw_columns": int(raw_df.shape[1]),
        "raw_nulls": int(raw_df.isnull().sum().sum()),
        "raw_duplicates": int(raw_df.duplicated().sum()),
        "steps": [],
    }

    df = raw_df.copy()

    # 1. Standardize column names (strip whitespace)
    df.columns = [str(c).strip() for c in df.columns]

    # 2. Remove exact duplicate rows if present
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        report["steps"].append(f"Removed {dup_count:,} exact duplicate rows.")
    else:
        report["steps"].append("Verified 0 exact duplicate rows.")

    # 3. Strip whitespace from string columns & standardize blanks to NaN
    obj_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in obj_cols:
        df[col] = df[col].astype("string").str.strip().replace({"": pd.NA, "NA": pd.NA, "null": pd.NA})

    # 4. Domain-aware NASA FIRMS satellite enrichment (runs safely if columns exist)
    if "acq_date" in df.columns:
        df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce")
        invalid_dates = int(df["acq_date"].isna().sum())
        if invalid_dates > 0:
            df = df.dropna(subset=["acq_date"])
        report["steps"].append(
            f"Parsed `acq_date` to datetime (dropped {invalid_dates} invalid date rows)."
        )

    if {"acq_date", "acq_time"}.issubset(df.columns):
        # Pad unformatted HHMM integer (e.g., 529 -> '0529') and convert UTC -> PKT (UTC+5)
        time_str = (
            pd.to_numeric(df["acq_time"], errors="coerce")
            .fillna(0)
            .astype(int)
            .astype(str)
            .str.zfill(4)
        )
        df["acq_time_utc"] = time_str.str.slice(0, 2) + ":" + time_str.str.slice(2, 4)
        dt_utc = pd.to_datetime(
            df["acq_date"].dt.strftime("%Y-%m-%d") + " " + df["acq_time_utc"],
            errors="coerce",
        )
        df["acq_datetime_pkt"] = dt_utc + pd.Timedelta(hours=5)
        df["hour_pkt"] = df["acq_datetime_pkt"].dt.hour
        df["month_num"] = df["acq_date"].dt.month
        df["month_name"] = df["acq_date"].dt.strftime("%b")
        df["season"] = df["month_num"].map(SEASON_MAP)
        report["steps"].append(
            "Zero-padded `acq_time` (HHMM) and derived Pakistan Standard Time (`acq_datetime_pkt`, `hour_pkt`, `month_name`, `season`)."
        )

    if "daynight" in df.columns:
        df["pass_period"] = df["daynight"].map(DAYNIGHT_MAP).fillna(df["daynight"].astype(str))
        report["steps"].append("Mapped `daynight` codes (`D`/`N`) to `Daytime Pass` / `Nighttime Pass`.")

    if "type" in df.columns:
        df["source_type"] = (
            pd.to_numeric(df["type"], errors="coerce")
            .map(FIRMS_TYPE_MAP)
            .fillna("Unknown Source")
        )
        report["steps"].append("Mapped numeric `type` codes (0, 2, 3) to official NASA FIRMS source labels.")

    if "confidence" in df.columns:
        conf_num = pd.to_numeric(df["confidence"], errors="coerce")
        if conf_num.notna().mean() > 0.5:
            df["confidence"] = conf_num
            df["confidence_tier"] = pd.cut(
                df["confidence"],
                bins=[-1, 29, 79, 100],
                labels=["Low (<30%)", "Nominal (30-79%)", "High (80-100%)"],
            ).astype(str)
            low_conf = int((df["confidence"] < 30).sum())
            report["steps"].append(
                f"Categorized `confidence` (0-100%) into NASA `confidence_tier` ({low_conf:,} low-confidence detections flagged)."
            )

    if {"brightness", "bright_t31"}.issubset(df.columns):
        df["brightness_c"] = (pd.to_numeric(df["brightness"], errors="coerce") - 273.15).round(2)
        df["temp_anomaly_k"] = (
            pd.to_numeric(df["brightness"], errors="coerce")
            - pd.to_numeric(df["bright_t31"], errors="coerce")
        ).round(2)
        report["steps"].append(
            "Converted Kelvin brightness to Celsius (`brightness_c`) and computed thermal contrast (`temp_anomaly_k = brightness - bright_t31`)."
        )

    if {"latitude", "longitude"}.issubset(df.columns):
        # Validate Pakistan geographic bounding box (approx 23.5-37.2 N, 60.8-77.8 E)
        df["region"] = classify_pakistan_region(df["latitude"], df["longitude"])
        report["steps"].append(
            "Assigned coordinates (`latitude`, `longitude`) to approximate coordinate-based Pakistan zones (`region`; bounding-box estimates, not official administrative polygons)."
        )

    if "frp" in df.columns:
        q1 = df["frp"].quantile(0.25)
        q3 = df["frp"].quantile(0.75)
        iqr = q3 - q1
        upper_fence = q3 + 1.5 * iqr
        df["is_frp_outlier"] = df["frp"] > upper_fence
        df["frp_intensity_tier"] = pd.cut(
            df["frp"],
            bins=[-0.01, 10.0, 30.0, 100.0, float("inf")],
            labels=["Low (<10 MW)", "Moderate (10-30 MW)", "High (30-100 MW)", "Extreme (>100 MW)"],
        ).astype(str)
        outlier_count = int(df["is_frp_outlier"].sum())
        report["frp_iqr_upper_fence"] = round(float(upper_fence), 2)
        report["frp_outlier_count"] = outlier_count
        report["steps"].append(
            f"Categorized `frp` into radiative intensity tiers (`frp_intensity_tier`) and flagged {outlier_count:,} IQR outliers above {upper_fence:.1f} MW (preserved for analysis & toggleable in dashboard)."
        )

    # 5. Handle any remaining missing values generically (for any dropped-in dataset)
    remaining_nulls = int(df.isnull().sum().sum())
    if remaining_nulls > 0:
        for col in df.select_dtypes(include=[np.number]).columns:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
        for col in df.select_dtypes(include=["object", "string", "category"]).columns:
            if df[col].isna().any():
                df[col] = df[col].fillna("Unknown")
        report["steps"].append(
            f"Imputed {remaining_nulls:,} missing values (median for numeric, 'Unknown' for categorical)."
        )

    report["clean_rows"] = int(len(df))
    report["clean_columns"] = int(df.shape[1])
    report["clean_nulls"] = int(df.isnull().sum().sum())
    return df, report


def detect_schema(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Dynamically detect date, numeric, and categorical columns so the dashboard
    continues working even if a different CSV with extra columns is dropped in.
    """
    date_cols = df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()
    if not date_cols:
        for col in df.columns:
            if "date" in col.lower() or "time" in col.lower():
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().mean() > 0.8:
                    date_cols.append(col)

    numeric_cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns.tolist()
        if c not in {"type", "version", "month_num", "acq_time"}
    ]

    categorical_cols = [
        c
        for c in df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
        if c not in {"acq_time_utc"} and df[c].nunique(dropna=True) <= 50
    ]

    primary_date = "acq_date" if "acq_date" in date_cols else (date_cols[0] if date_cols else None)
    return {
        "date_cols": date_cols,
        "primary_date": primary_date,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
    }


def apply_filters(
    df: pd.DataFrame,
    *,
    date_col: Optional[str] = None,
    date_range: Optional[Tuple[Any, Any]] = None,
    category_col: Optional[str] = None,
    category_value: str = "All",
    numeric_col: Optional[str] = None,
    numeric_range: Optional[Tuple[float, float]] = None,
    multiselect_col: Optional[str] = None,
    multiselect_values: Optional[List[str]] = None,
    search_text: str = "",
    exclude_frp_outliers: bool = False,
) -> pd.DataFrame:
    """
    Apply all 6 linked dashboard filters to the DataFrame and return the filtered copy.
    Every chart and KPI card consumes the exact same filtered DataFrame.
    """
    filtered = df.copy()

    # 1. Date / Time Range Filter
    if date_col and date_col in filtered.columns and date_range and len(date_range) == 2:
        start_dt = pd.to_datetime(date_range[0])
        end_dt = pd.to_datetime(date_range[1])
        filtered = filtered[(filtered[date_col] >= start_dt) & (filtered[date_col] <= end_dt)]

    # 2. Category Dropdown Filter
    if category_col and category_col in filtered.columns and category_value and category_value != "All":
        filtered = filtered[filtered[category_col].astype(str) == str(category_value)]

    # 3. Numerical Range Slider Filter
    if numeric_col and numeric_col in filtered.columns and numeric_range and len(numeric_range) == 2:
        lo, hi = numeric_range
        filtered = filtered[(filtered[numeric_col] >= lo) & (filtered[numeric_col] <= hi)]

    # 4. Multi-Select Filter
    if multiselect_col and multiselect_col in filtered.columns and multiselect_values is not None:
        if len(multiselect_values) == 0:
            return filtered.iloc[0:0]
        filtered = filtered[filtered[multiselect_col].astype(str).isin([str(v) for v in multiselect_values])]

    # 5. Search / Text Keyword Filter (searches across all string/categorical columns)
    if search_text and search_text.strip():
        keyword = search_text.strip().lower()
        text_cols = filtered.select_dtypes(include=["object", "string", "category"]).columns.tolist()
        if text_cols:
            mask = pd.Series(False, index=filtered.index)
            for col in text_cols:
                mask = mask | filtered[col].astype(str).str.lower().str.contains(keyword, regex=False, na=False)
            filtered = filtered[mask]

    # Optional outlier toggle for cleaner statistical views
    if exclude_frp_outliers and "is_frp_outlier" in filtered.columns:
        filtered = filtered[~filtered["is_frp_outlier"]]

    return filtered


def compute_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute top-level KPI metrics (total records, key averages, notable highs & lows)."""
    total = int(len(df))
    if total == 0:
        return {
            "total_records": 0,
            "avg_frp": 0.0,
            "median_frp": 0.0,
            "p90_frp": 0.0,
            "max_frp": 0.0,
            "min_frp": 0.0,
            "avg_brightness": 0.0,
            "max_brightness": 0.0,
            "avg_confidence": 0.0,
            "top_region": "N/A",
            "peak_month": "N/A",
        }

    avg_frp = float(df["frp"].mean()) if "frp" in df.columns else 0.0
    median_frp = float(df["frp"].median()) if "frp" in df.columns else 0.0
    p90_frp = float(df["frp"].quantile(0.90)) if "frp" in df.columns else 0.0
    max_frp = float(df["frp"].max()) if "frp" in df.columns else 0.0
    min_frp = float(df["frp"].min()) if "frp" in df.columns else 0.0
    avg_bright = float(df["brightness"].mean()) if "brightness" in df.columns else 0.0
    max_bright = float(df["brightness"].max()) if "brightness" in df.columns else 0.0
    avg_conf = float(df["confidence"].mean()) if "confidence" in df.columns else 0.0

    top_region = (
        str(df["region"].value_counts().idxmax())
        if "region" in df.columns and not df["region"].empty
        else "N/A"
    )
    peak_month = (
        str(df["month_name"].value_counts().idxmax())
        if "month_name" in df.columns and not df["month_name"].empty
        else "N/A"
    )

    return {
        "total_records": total,
        "avg_frp": round(avg_frp, 2),
        "median_frp": round(median_frp, 2),
        "p90_frp": round(p90_frp, 1),
        "max_frp": round(max_frp, 2),
        "min_frp": round(min_frp, 2),
        "avg_brightness": round(avg_bright, 1),
        "max_brightness": round(max_bright, 1),
        "avg_confidence": round(avg_conf, 1),
        "top_region": top_region,
        "peak_month": peak_month,
    }


def compute_satellite_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean satellite-wise telemetry comparison table (Terra vs. Aqua)."""
    if df.empty or "satellite" not in df.columns:
        return pd.DataFrame()
    total = len(df)
    summary = (
        df.groupby("satellite", observed=True)
        .agg(
            Pixels=("frp", "size"),
            Mean_FRP_MW=("frp", "mean"),
            Median_FRP_MW=("frp", "median"),
            P90_FRP_MW=("frp", lambda s: s.quantile(0.90)),
            Max_FRP_MW=("frp", "max"),
            Mean_Brightness_K=("brightness", "mean"),
            Mean_Confidence_Pct=("confidence", "mean"),
        )
        .reset_index()
    )
    summary.insert(2, "Share_Pct", (summary["Pixels"] / total * 100).round(1))
    for col in ["Mean_FRP_MW", "Median_FRP_MW", "P90_FRP_MW", "Max_FRP_MW", "Mean_Brightness_K", "Mean_Confidence_Pct"]:
        summary[col] = summary[col].round(2)
    summary.columns = [
        "Satellite",
        "Thermal Pixels",
        "Share (%)",
        "Mean FRP (MW)",
        "Median FRP (MW)",
        "P90 FRP (MW)",
        "Max FRP (MW)",
        "Mean Brightness (K)",
        "Mean Confidence (%)",
    ]
    return summary
