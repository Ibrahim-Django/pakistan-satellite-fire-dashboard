"""
Pakistan Satellite Active Fire & Thermal Anomaly Dashboard (NASA FIRMS MODIS 2025)
Interactive Streamlit application with:
- Zero-truncation responsive KPI cards
- 6 globally linked sidebar filters
- In-page sliding navigation tabs in strict sequential order (Charts 1 -> 10 + Bonus)
- 100% dynamic, filter-reactive descriptions underneath every chart
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import charts
import filters

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Pakistan Satellite Thermal & Fire Dashboard",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(120deg, #0F4C5C 0%, #1B6B7E 65%, #E36414 100%);
            padding: 1.35rem 1.75rem;
            border-radius: 12px;
            color: #FFFFFF;
            margin-bottom: 1.1rem;
            box-shadow: 0 4px 14px rgba(15, 76, 92, 0.16);
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.25;
        }
        .main-header p {
            margin: 0.45rem 0 0 0;
            font-size: 0.94rem;
            color: #F1F5F9;
            opacity: 0.96;
        }

        /* Responsive Zero-Truncation KPI Grid */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 0.85rem;
            margin: 0.5rem 0 1.05rem 0;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3.5px solid #0F4C5C;
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            min-width: 0;
        }
        .kpi-label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #475569;
            margin-bottom: 0.35rem;
            line-height: 1.3;
            white-space: normal;
            overflow: visible;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.2;
            letter-spacing: -0.02em;
            white-space: nowrap;
            overflow: visible;
            margin-bottom: 0.45rem;
        }
        .kpi-badge {
            display: inline-block;
            align-self: flex-start;
            background-color: #ECFDF5;
            color: #047857;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            white-space: normal;
            line-height: 1.3;
        }
        .kpi-badge.accent {
            background-color: #FFF7ED;
            color: #C2410C;
        }

        .insight-box {
            background-color: #FFF7ED;
            border-left: 4px solid #E36414;
            padding: 0.85rem 1.05rem;
            border-radius: 8px;
            font-size: 0.93rem;
            color: #1E293B;
            margin-bottom: 1.15rem;
            line-height: 1.5;
        }

        /* Sleek In-Page Sliding Tabs (Wrap cleanly so none clip offscreen) */
        div[data-testid="stTabs"] [role="tablist"] {
            flex-wrap: wrap;
            row-gap: 0.35rem;
            border-bottom: 2px solid #E2E8F0;
            padding-bottom: 0.25rem;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            background-color: #EDF2F7;
            border-radius: 8px 8px 0 0;
            padding: 0.48rem 0.85rem;
            font-weight: 600;
            font-size: 0.86rem;
            color: #334155;
            border: 1px solid #E2E8F0;
            border-bottom: none;
            margin-right: 0.22rem;
            transition: all 0.22s ease;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
            background-color: #E2E8F0;
            color: #0F4C5C;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            background-color: #0F4C5C;
            color: #FFFFFF;
            border-color: #0F4C5C;
        }
        div[data-testid="stTabs"] div[role="tabpanel"] {
            animation: slideFadeIn 0.28s ease-out;
            padding-top: 0.85rem;
        }
        @keyframes slideFadeIn {
            from {
                opacity: 0;
                transform: translateX(14px);
            }
            to {
                opacity: 1;
                transform: translateX(0);
            }
        }

        /* Dynamic Chart Description Card */
        .chart-desc {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0F4C5C;
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            margin: 0.35rem 0 1.75rem 0;
            font-size: 0.91rem;
            color: #334155;
            line-height: 1.55;
        }
        .chart-desc strong {
            color: #0F4C5C;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading and cleaning satellite dataset...")
def get_cleaned_dataset(csv_path_str: str):
    return filters.load_and_clean_data(Path(csv_path_str))


def _render_chart_with_desc(fig: plt.Figure, title_tag: str, description: str) -> None:
    """Render a large, crisp Matplotlib figure followed by its live description card."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.markdown(
        f"""
        <div class="chart-desc">
            <strong>{title_tag}:</strong> {description}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _describe_corr_strength(r: float) -> str:
    abs_r = abs(r)
    direction = "positive" if r >= 0 else "negative"
    if abs_r >= 0.7:
        return f"strong {direction}"
    if abs_r >= 0.4:
        return f"moderate {direction}"
    if abs_r >= 0.15:
        return f"weak {direction}"
    return "near-zero"


def _top_correlation_pairs(df: pd.DataFrame, numeric_cols: list[str]) -> Tuple[str, str]:
    """Compute strongest positive and negative correlation pairs dynamically from filtered data."""
    preferred = [
        "brightness",
        "bright_t31",
        "temp_anomaly_k",
        "frp",
        "confidence",
        "scan",
        "track",
        "latitude",
        "longitude",
    ]
    cols = [c for c in preferred if c in numeric_cols] + [c for c in numeric_cols if c not in preferred]
    cols = [c for c in cols if c in df.columns and df[c].nunique(dropna=True) > 1][:9]
    if len(cols) < 2:
        return ("N/A", "N/A")

    corr = df[cols].corr(numeric_only=True)
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr.iloc[i, j]
            if pd.notna(val):
                pairs.append((val, cols[i], cols[j]))
    if not pairs:
        return ("N/A", "N/A")

    pairs.sort(key=lambda x: x[0])
    min_r, min_a, min_b = pairs[0]
    max_r, max_a, max_b = pairs[-1]
    pos_txt = f"<code>{max_a}</code> &amp; <code>{max_b}</code> (<strong>r = {max_r:+.2f}</strong>)"
    neg_txt = f"<code>{min_a}</code> &amp; <code>{min_b}</code> (<strong>r = {min_r:+.2f}</strong>)"
    return pos_txt, neg_txt


def main() -> None:
    csv_files = filters.discover_csv_files()
    if not csv_files:
        st.error(
            "No CSV dataset found inside the `data/` folder. "
            "Please place `modis_2025_Pakistan.csv` (or another CSV) in `data/`."
        )
        st.stop()

    # -----------------------------------------------------------------------
    # Sidebar: Dataset Selector & All 6 Linked Filters
    # -----------------------------------------------------------------------
    st.sidebar.title("🛰️ Satellite Control Panel")
    st.sidebar.caption("All 6 filters below dynamically update every KPI, chart, and description.")

    file_names = [f.name for f in csv_files]
    selected_file_name = st.sidebar.selectbox(
        "Active Dataset (`data/`)",
        options=file_names,
        index=0,
        help="Drop any CSV into the `data/` folder to explore it automatically.",
    )
    selected_path = next(f for f in csv_files if f.name == selected_file_name)

    df, cleaning_report = get_cleaned_dataset(str(selected_path))
    schema = filters.detect_schema(df)

    date_col = schema["primary_date"]
    cat_cols = schema["categorical_cols"]
    num_cols = schema["numeric_cols"]

    default_cat = "satellite" if "satellite" in cat_cols else (cat_cols[0] if cat_cols else None)
    default_multi = "region" if "region" in cat_cols else (cat_cols[1] if len(cat_cols) > 1 else default_cat)
    default_num = "frp" if "frp" in num_cols else (num_cols[0] if num_cols else None)

    min_date = df[date_col].min().date() if date_col else None
    max_date = df[date_col].max().date() if date_col else None
    multi_options = sorted(df[default_multi].dropna().astype(str).unique().tolist()) if default_multi else []
    cat_options = ["All"] + (sorted(df[default_cat].dropna().astype(str).unique().tolist()) if default_cat else [])

    dataset_key = f"dataset_{selected_file_name}"
    if st.session_state.get("active_dataset_key") != dataset_key:
        st.session_state["active_dataset_key"] = dataset_key
        if date_col:
            st.session_state["f_date_range"] = (min_date, max_date)
        st.session_state["f_category"] = "All"
        st.session_state["f_num_col"] = default_num
        if default_num:
            st.session_state["f_num_range"] = (
                float(df[default_num].min()),
                float(df[default_num].max()),
            )
        st.session_state["f_multiselect"] = multi_options
        st.session_state["f_search"] = ""
        st.session_state["f_exclude_outliers"] = False

    def reset_all_filters() -> None:
        if date_col:
            st.session_state["f_date_range"] = (min_date, max_date)
        st.session_state["f_category"] = "All"
        st.session_state["f_num_col"] = default_num
        if default_num:
            st.session_state["f_num_range"] = (
                float(df[default_num].min()),
                float(df[default_num].max()),
            )
        st.session_state["f_multiselect"] = multi_options
        st.session_state["f_search"] = ""
        st.session_state["f_exclude_outliers"] = False

    st.sidebar.markdown("---")

    # Filter 1: Date / Time Range Filter
    selected_date_range = None
    if date_col and min_date and max_date:
        selected_date_range = st.sidebar.date_input(
            "1. Date Range Filter",
            min_value=min_date,
            max_value=max_date,
            key="f_date_range",
        )

    # Filter 2: Category Dropdown Filter
    selected_category = "All"
    if default_cat:
        selected_category = st.sidebar.selectbox(
            f"2. Category Filter ({charts._label(default_cat)})",
            options=cat_options,
            key="f_category",
        )

    # Filter 3: Numerical Range Slider
    selected_num_col = default_num
    selected_num_range = None
    if num_cols:
        selected_num_col = st.sidebar.selectbox(
            "3. Numerical Column for Range Slider",
            options=num_cols,
            format_func=charts._label,
            key="f_num_col",
        )
        n_min = float(df[selected_num_col].min())
        n_max = float(df[selected_num_col].max())
        cur_val = st.session_state.get("f_num_range", (n_min, n_max))
        if cur_val[0] < n_min or cur_val[1] > n_max or cur_val[0] > cur_val[1]:
            st.session_state["f_num_range"] = (n_min, n_max)
        if n_min < n_max:
            selected_num_range = st.sidebar.slider(
                f"Range: {charts._label(selected_num_col)}",
                min_value=n_min,
                max_value=n_max,
                key="f_num_range",
            )

    # Filter 4: Multi-Select Filter
    selected_multi = None
    if default_multi:
        selected_multi = st.sidebar.multiselect(
            f"4. Multi-Select Filter ({charts._label(default_multi)})",
            options=multi_options,
            key="f_multiselect",
        )

    # Filter 5: Search / Text Keyword Filter
    search_text = st.sidebar.text_input(
        "5. Search / Keyword Filter",
        placeholder="e.g., Punjab, Aqua, Nighttime, Smog, Static...",
        key="f_search",
    )

    # Optional Outlier Toggle
    exclude_outliers = False
    if "is_frp_outlier" in df.columns:
        exclude_outliers = st.sidebar.checkbox(
            "Exclude Extreme FRP Outliers (IQR)",
            key="f_exclude_outliers",
            help=f"Hides detections above the IQR upper fence ({cleaning_report.get('frp_iqr_upper_fence', 'N/A')} MW).",
        )

    # Filter 6: Reset / Clear Filters Button
    st.sidebar.markdown("---")
    st.sidebar.button(
        "🔄 Reset / Clear All Filters",
        on_click=reset_all_filters,
        width="stretch",
        type="primary",
    )

    # Apply all filters once -> feeds every KPI card, every chart, and every live description
    date_tuple = (
        selected_date_range
        if isinstance(selected_date_range, tuple) and len(selected_date_range) == 2
        else None
    )
    filtered_df = filters.apply_filters(
        df,
        date_col=date_col,
        date_range=date_tuple,
        category_col=default_cat,
        category_value=selected_category,
        numeric_col=selected_num_col,
        numeric_range=selected_num_range,
        multiselect_col=default_multi,
        multiselect_values=selected_multi,
        search_text=search_text,
        exclude_frp_outliers=exclude_outliers,
    )

    # -----------------------------------------------------------------------
    # Header Banner
    # -----------------------------------------------------------------------
    st.markdown(
        """
        <div class="main-header">
            <h1>🛰️ Pakistan Satellite Active Fire &amp; Thermal Anomaly Dashboard</h1>
            <p>
                Interactive Exploratory Data Analysis of NASA FIRMS MODIS (Terra &amp; Aqua) satellite
                observations across Pakistan — using NASA's latest complete validated annual country
                archive (2025: Jan 1 – Dec 31).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # Top KPI Cards (Responsive HTML Grid — Zero "..." Truncation)
    # -----------------------------------------------------------------------
    kpis: Dict[str, Any] = filters.compute_kpis(filtered_df)
    pct_shown = (kpis["total_records"] / len(df) * 100) if len(df) > 0 else 0.0

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">MODIS Thermal Pixels</div>
                <div class="kpi-value">{kpis['total_records']:,}</div>
                <div class="kpi-badge">{pct_shown:.1f}% of {len(df):,} total</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Mean Fire Radiative Power</div>
                <div class="kpi-value">{kpis['avg_frp']:.2f} MW</div>
                <div class="kpi-badge">Median: {kpis['median_frp']:.1f} MW</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Peak FRP (Notable High)</div>
                <div class="kpi-value">{kpis['max_frp']:.1f} MW</div>
                <div class="kpi-badge accent">P90: {kpis['p90_frp']:.1f} MW | Peak: {kpis['peak_month']}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Mean Brightness Temp</div>
                <div class="kpi-value">{kpis['avg_brightness']:.1f} K</div>
                <div class="kpi-badge accent">Max: {kpis['max_brightness']:.1f} K</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Mean Detection Confidence</div>
                <div class="kpi-value">{kpis['avg_confidence']:.1f}%</div>
                <div class="kpi-badge">Top Zone: {kpis['top_region']}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if filtered_df.empty:
        st.warning(
            "No satellite detections match your current filter combination. "
            "Click **Reset / Clear All Filters** in the sidebar to restore the full dataset."
        )
        st.stop()

    # Build a concise active-filter context string for dynamic descriptions
    active_start = filtered_df[date_col].min().strftime("%d %b %Y") if date_col else "N/A"
    active_end = filtered_df[date_col].max().strftime("%d %b %Y") if date_col else "N/A"
    sat_scope = f"{selected_category} satellite" if selected_category != "All" else "both Aqua & Terra satellites"
    search_note = f" matching keyword <strong>\"{search_text.strip()}\"</strong>" if search_text.strip() else ""

    # Live Summary Box (Scientifically accurate pixel-level phrasing)
    st.markdown(
        f"""
        <div class="insight-box">
            <strong>Live Summary ({active_start} – {active_end}):</strong> Showing
            <strong>{kpis['total_records']:,}</strong> MODIS 1 km thermal anomaly detections ({pct_shown:.1f}% of dataset)
            from <strong>{sat_scope}</strong>{search_note}. The highest concentration occurs in the
            <strong>{kpis['top_region']}</strong> coordinate zone, monthly activity peaks in
            <strong>{kpis['peak_month']}</strong>, median FRP is <strong>{kpis['median_frp']:.1f} MW</strong>
            (mean <strong>{kpis['avg_frp']:.2f} MW</strong>), and peak FRP reaches
            <strong>{kpis['max_frp']:.1f} MW</strong>.<br/>
            <span style="font-size:0.83rem; color:#64748B;">
                <em>Scientific Note:</em> Each record is a satellite-detected 1 km thermal hotspot pixel (active fires,
                agricultural residue burning, or static industrial heat sources) — not a confirmed count of individual
                ground fire incidents. Region labels are approximate coordinate bounding zones.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # In-Page Sliding Navigation Tabs — Strict Sequential Order (1 -> 10 + Bonus + Advanced)
    # -----------------------------------------------------------------------
    tab_1_2, tab_3_4, tab_5_6, tab_7_8, tab_9_10, tab_bonus, tab_adv, tab_data = st.tabs(
        [
            "📊 1–2: Pie & Hist",
            "📈 3–4: Line & Bar",
            "🔬 5–6: Scatter & Box",
            "🔥 7–8: Heat & Area",
            "🎻 9–10: Count & Violin",
            "🗺️ Bonus: Map",
            "🛰️ Advanced Analytics",
            "🧹 Cleaning & Data",
        ]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Chart 1 (Pie Chart) & Chart 2 (Histogram)
    # -----------------------------------------------------------------------
    with tab_1_2:
        c1, c2 = st.columns(2)
        with c1:
            pie_cat = st.selectbox(
                "Chart 1 — Pie Chart Category",
                options=cat_cols,
                index=cat_cols.index("confidence_tier") if "confidence_tier" in cat_cols else 0,
                format_func=charts._label,
                key="ctrl_pie_cat",
            )
        with c2:
            hist_col = st.selectbox(
                "Chart 2 — Histogram Numerical Column",
                options=num_cols,
                index=num_cols.index("brightness") if "brightness" in num_cols else 0,
                format_func=charts._label,
                key="ctrl_hist_col",
            )

        # Chart 1 — Pie Chart + Live Dynamic Description
        pie_counts = filtered_df[pie_cat].astype(str).value_counts()
        top_pie_k, top_pie_v = str(pie_counts.index[0]), int(pie_counts.iloc[0])
        top_pie_pct = top_pie_v / len(filtered_df) * 100
        low_pie_k, low_pie_v = str(pie_counts.index[-1]), int(pie_counts.iloc[-1])
        low_pie_pct = low_pie_v / len(filtered_df) * 100
        pie_desc = (
            f"Shows the proportional breakdown of the <strong>{len(filtered_df):,}</strong> filtered detections "
            f"across <strong>{len(pie_counts)}</strong> unique <strong>{charts._label(pie_cat)}</strong> categories "
            f"({active_start} – {active_end}). <strong>{top_pie_k}</strong> holds the largest share with "
            f"<strong>{top_pie_v:,}</strong> detections (<strong>{top_pie_pct:.1f}%</strong>)"
            + (
                f", while <strong>{low_pie_k}</strong> has the smallest share with "
                f"<strong>{low_pie_v:,}</strong> detections (<strong>{low_pie_pct:.1f}%</strong>)."
                if len(pie_counts) > 1
                else " (only one category is present under the active filters)."
            )
        )
        _render_chart_with_desc(
            charts.plot_pie_chart(filtered_df, cat_col=pie_cat),
            f"Chart 1 — Pie Chart ({charts._label(pie_cat)})",
            pie_desc,
        )

        # Chart 2 — Histogram + Live Dynamic Description
        h_ser = pd.to_numeric(filtered_df[hist_col], errors="coerce").dropna()
        h_mean, h_med = float(h_ser.mean()), float(h_ser.median())
        h_min, h_max, h_std = float(h_ser.min()), float(h_ser.max()), float(h_ser.std()) if len(h_ser) > 1 else 0.0
        if h_mean > h_med * 1.03:
            skew_txt = "right-skewed (pulled upward by high-intensity extreme detections)"
        elif h_mean < h_med * 0.97:
            skew_txt = "left-skewed (pulled downward by lower-value observations)"
        else:
            skew_txt = "approximately symmetric around the center"
        hist_desc = (
            f"Displays the frequency distribution and KDE density curve of <strong>{charts._label(hist_col)}</strong> "
            f"for the <strong>{len(h_ser):,}</strong> filtered detections. Values span from "
            f"<strong>{h_min:.2f}</strong> to <strong>{h_max:.2f}</strong> (std dev: <strong>{h_std:.2f}</strong>), "
            f"with a mean of <strong>{h_mean:.2f}</strong> (crimson dashed line) and median of "
            f"<strong>{h_med:.2f}</strong> (amber dash-dot line) — indicating a distribution that is {skew_txt}."
        )
        _render_chart_with_desc(
            charts.plot_histogram(filtered_df, num_col=hist_col),
            f"Chart 2 — Histogram & KDE ({charts._label(hist_col)})",
            hist_desc,
        )

    # -----------------------------------------------------------------------
    # TAB 2: Chart 3 (Line Chart) & Chart 4 (Bar Chart)
    # -----------------------------------------------------------------------
    with tab_3_4:
        c3_ctrl, c4_ctrl = st.columns(2)
        with c3_ctrl:
            line_granularity = st.selectbox(
                "Chart 3 — Temporal Granularity",
                options=["Auto", "Monthly", "Weekly", "Daily"],
                index=0,
                help="Switch between Monthly, Weekly, or Daily (with 7-day rolling mean) thermal anomaly trends.",
                key="ctrl_line_gran",
            )
        with c4_ctrl:
            bar_num = st.selectbox(
                "Chart 4 — Bar Chart Numerical Metric",
                options=num_cols,
                index=num_cols.index("frp") if "frp" in num_cols else 0,
                format_func=charts._label,
                key="ctrl_bar_num",
            )

        # Chart 3 — Line Chart + Live Dynamic Description
        temp_t = filtered_df.dropna(subset=[date_col]).copy() if date_col else filtered_df.copy()
        span_days = int((temp_t[date_col].max() - temp_t[date_col].min()).days) if (date_col and not temp_t.empty) else 0
        gran_map = {"Daily": "D", "Weekly": "W", "Monthly": "ME"}
        freq = gran_map.get(line_granularity, "ME" if span_days > 120 else ("W" if span_days > 35 else "D"))
        freq_word = {"ME": "monthly", "W": "weekly", "D": "daily"}[freq]
        fmt_str = "%b %Y" if freq == "ME" else "%d %b %Y"
        resampled = temp_t.set_index(date_col).resample(freq).size() if (date_col and not temp_t.empty) else pd.Series(dtype=int)
        if not resampled.empty:
            pk_dt, pk_cnt = resampled.idxmax().strftime(fmt_str), int(resampled.max())
            lo_dt, lo_cnt = resampled.idxmin().strftime(fmt_str), int(resampled.min())
            line_desc = (
                f"Tracks {freq_word} MODIS thermal pixel counts (left axis"
                + (" with 7-day rolling average" if freq == "D" and len(resampled) >= 14 else "")
                + f") alongside mean Fire Radiative Power (dashed orange line, right axis) from "
                f"<strong>{active_start}</strong> to <strong>{active_end}</strong> ({span_days + 1} days). "
                f"Activity peaks at <strong>{pk_cnt:,}</strong> thermal pixels in <strong>{pk_dt}</strong> and "
                f"reaches a minimum of <strong>{lo_cnt:,}</strong> in <strong>{lo_dt}</strong>, with a filtered "
                f"mean FRP of <strong>{kpis['avg_frp']:.2f} MW</strong> (median <strong>{kpis['median_frp']:.1f} MW</strong>)."
            )
        else:
            line_desc = "Shows temporal trends of MODIS thermal anomaly detections and mean Fire Radiative Power across the selected date range."

        _render_chart_with_desc(
            charts.plot_line_chart(filtered_df, date_col=date_col or "acq_date", granularity=line_granularity),
            f"Chart 3 — Line Chart ({freq_word.title()} Thermal Activity & Intensity)",
            line_desc,
        )

        # Chart 4 — Bar Chart + Live Dynamic Description
        bar_cat = "region" if "region" in filtered_df.columns else cat_cols[0]
        bar_means = filtered_df.groupby(bar_cat, observed=True)[bar_num].mean().dropna().sort_values(ascending=False)
        if not bar_means.empty:
            hi_cat, hi_val = str(bar_means.index[0]), float(bar_means.iloc[0])
            lo_cat, lo_val = str(bar_means.index[-1]), float(bar_means.iloc[-1])
            bar_desc = (
                f"Compares mean <strong>{charts._label(bar_num)}</strong> across the "
                f"<strong>{len(bar_means)}</strong> active <strong>{charts._label(bar_cat)}</strong> groups "
                f"(highest bar highlighted in orange). Under current filters, <strong>{hi_cat}</strong> ranks "
                f"highest at <strong>{hi_val:.2f}</strong>"
                + (
                    f", compared to <strong>{lo_cat}</strong> at the lowest average of "
                    f"<strong>{lo_val:.2f}</strong> (a difference of <strong>{hi_val - lo_val:.2f}</strong>)."
                    if len(bar_means) > 1
                    else "."
                )
            )
        else:
            bar_desc = f"Compares average {charts._label(bar_num)} across categories."

        _render_chart_with_desc(
            charts.plot_bar_chart(filtered_df, cat_col=bar_cat, num_col=bar_num),
            f"Chart 4 — Bar Chart (Average {charts._label(bar_num)} by {charts._label(bar_cat)})",
            bar_desc,
        )

    # -----------------------------------------------------------------------
    # TAB 3: Chart 5 (Scatter Plot) & Chart 6 (Box Plot)
    # -----------------------------------------------------------------------
    with tab_5_6:
        c5a, c5b, c6a = st.columns(3)
        with c5a:
            scatter_x = st.selectbox(
                "Chart 5 — Scatter X-Axis",
                options=num_cols,
                index=num_cols.index("brightness") if "brightness" in num_cols else 0,
                format_func=charts._label,
                key="ctrl_scatter_x",
            )
        with c5b:
            scatter_y = st.selectbox(
                "Chart 5 — Scatter Y-Axis",
                options=num_cols,
                index=num_cols.index("frp") if "frp" in num_cols else (1 if len(num_cols) > 1 else 0),
                format_func=charts._label,
                key="ctrl_scatter_y",
            )
        with c6a:
            box_num = st.selectbox(
                "Chart 6 — Box Plot Numerical Feature",
                options=num_cols,
                index=num_cols.index("brightness") if "brightness" in num_cols else 0,
                format_func=charts._label,
                key="ctrl_box_num",
            )

        # Chart 5 — Scatter Plot + Live Dynamic Description
        pair_r = filtered_df[[scatter_x, scatter_y]].corr(numeric_only=True).iloc[0, 1]
        peak_row = filtered_df.loc[filtered_df[scatter_y].idxmax()]
        if pd.notna(pair_r):
            r_summary = f"a <strong>{_describe_corr_strength(float(pair_r))}</strong> relationship (<strong>r = {pair_r:+.2f}</strong>)"
        else:
            r_summary = "insufficient variance to compute Pearson correlation"
        scatter_desc = (
            f"Plots individual detections from <strong>{sat_scope}</strong> comparing "
            f"<strong>{charts._label(scatter_x)}</strong> against <strong>{charts._label(scatter_y)}</strong>. "
            f"Across the <strong>{len(filtered_df):,}</strong> filtered records, these two variables exhibit "
            f"{r_summary}. The highest <strong>{charts._label(scatter_y)}</strong> reading reaches "
            f"<strong>{float(peak_row[scatter_y]):.2f}</strong> (with {charts._label(scatter_x)} = "
            f"<strong>{float(peak_row[scatter_x]):.2f}</strong>"
            + (f" in <strong>{peak_row['region']}</strong>" if "region" in filtered_df.columns else "")
            + ")."
        )
        _render_chart_with_desc(
            charts.plot_scatter_plot(
                filtered_df,
                x_col=scatter_x,
                y_col=scatter_y,
                hue_col="satellite" if "satellite" in filtered_df.columns else None,
            ),
            f"Chart 5 — Scatter Plot ({charts._label(scatter_x)} vs. {charts._label(scatter_y)})",
            scatter_desc,
        )

        # Chart 6 — Box Plot + Live Dynamic Description
        box_cat = "region" if "region" in filtered_df.columns else cat_cols[0]
        grp_stats = filtered_df.groupby(box_cat, observed=True)[box_num].agg(
            median="median",
            q1=lambda s: s.quantile(0.25),
            q3=lambda s: s.quantile(0.75),
        )
        grp_stats["iqr"] = grp_stats["q3"] - grp_stats["q1"]
        hi_med_cat = str(grp_stats["median"].idxmax())
        hi_med_val = float(grp_stats.loc[hi_med_cat, "median"])
        wide_iqr_cat = str(grp_stats["iqr"].idxmax())
        wide_iqr_val = float(grp_stats.loc[wide_iqr_cat, "iqr"])
        q1_all, q3_all = filtered_df[box_num].quantile(0.25), filtered_df[box_num].quantile(0.75)
        iqr_all = q3_all - q1_all
        n_out = int(((filtered_df[box_num] < q1_all - 1.5 * iqr_all) | (filtered_df[box_num] > q3_all + 1.5 * iqr_all)).sum())
        box_desc = (
            f"Visualizes the median, interquartile range (IQR), and outlier dots of "
            f"<strong>{charts._label(box_num)}</strong> across <strong>{len(grp_stats)}</strong> "
            f"<strong>{charts._label(box_cat)}</strong> groups. In this filtered view, "
            f"<strong>{hi_med_cat}</strong> shows the highest median (<strong>{hi_med_val:.2f}</strong>), "
            f"<strong>{wide_iqr_cat}</strong> has the widest spread (IQR = <strong>{wide_iqr_val:.2f}</strong>), "
            f"and <strong>{n_out:,}</strong> detections fall beyond the 1.5×IQR outlier fences."
        )
        _render_chart_with_desc(
            charts.plot_box_plot(filtered_df, cat_col=box_cat, num_col=box_num),
            f"Chart 6 — Box Plot ({charts._label(box_num)} by {charts._label(box_cat)})",
            box_desc,
        )

    # -----------------------------------------------------------------------
    # TAB 4: Chart 7 (Heatmap) & Chart 8 (Area Chart)
    # -----------------------------------------------------------------------
    with tab_7_8:
        # Chart 7 — Correlation Heatmap + Live Dynamic Description
        pos_pair, neg_pair = _top_correlation_pairs(filtered_df, num_cols)
        heatmap_desc = (
            f"Computes the pairwise Pearson correlation matrix across all varying numerical satellite telemetry "
            f"features for the <strong>{len(filtered_df):,}</strong> filtered observations (red = positive, "
            f"blue = negative). Under the current filters, the strongest positive correlation is between "
            f"{pos_pair}, while the lowest/most negative correlation is between {neg_pair}."
        )
        _render_chart_with_desc(
            charts.plot_heatmap(filtered_df, numeric_cols=num_cols),
            "Chart 7 — Correlation Matrix Heatmap (Satellite Telemetry)",
            heatmap_desc,
        )

        # Chart 8 — Area Chart + Live Dynamic Description
        if date_col and not filtered_df.empty:
            daily_cnt = filtered_df.dropna(subset=[date_col]).groupby(date_col).size().sort_index()
            avg_daily = float(daily_cnt.mean()) if not daily_cnt.empty else 0.0
            busiest_day = daily_cnt.idxmax().strftime("%d %b %Y") if not daily_cnt.empty else "N/A"
            busiest_cnt = int(daily_cnt.max()) if not daily_cnt.empty else 0
            area_desc = (
                f"Accumulates satellite detections day-by-day from <strong>{active_start}</strong> to "
                f"<strong>{active_end}</strong>, climbing to a cumulative total of "
                f"<strong>{len(filtered_df):,}</strong> events across <strong>{len(daily_cnt):,}</strong> active days "
                f"(averaging <strong>{avg_daily:.1f}</strong> detections per active day). The single busiest day "
                f"in this filtered window was <strong>{busiest_day}</strong> with <strong>{busiest_cnt:,}</strong> detections."
            )
        else:
            area_desc = f"Shows the cumulative growth of {len(filtered_df):,} satellite detections over time."

        _render_chart_with_desc(
            charts.plot_area_chart(filtered_df, date_col=date_col or "acq_date"),
            "Chart 8 — Area Chart (Cumulative Satellite Detections)",
            area_desc,
        )

    # -----------------------------------------------------------------------
    # TAB 5: Chart 9 (Count Plot) & Chart 10 (Violin Plot)
    # -----------------------------------------------------------------------
    with tab_9_10:
        c9, c10a, c10b = st.columns(3)
        with c9:
            count_cat = st.selectbox(
                "Chart 9 — Count Plot Category",
                options=cat_cols,
                index=cat_cols.index("region") if "region" in cat_cols else 0,
                format_func=charts._label,
                key="ctrl_count_cat",
            )
        with c10a:
            violin_cat = st.selectbox(
                "Chart 10 — Violin Plot Category",
                options=cat_cols,
                index=cat_cols.index("pass_period") if "pass_period" in cat_cols else 0,
                format_func=charts._label,
                key="ctrl_violin_cat",
            )
        with c10b:
            violin_num = st.selectbox(
                "Chart 10 — Violin Numerical Feature",
                options=num_cols,
                index=num_cols.index("confidence") if "confidence" in num_cols else 0,
                format_func=charts._label,
                key="ctrl_violin_num",
            )

        # Chart 9 — Count Plot + Live Dynamic Description
        cnt_ser = filtered_df[count_cat].astype(str).value_counts()
        top_c_k, top_c_v = str(cnt_ser.index[0]), int(cnt_ser.iloc[0])
        top_c_pct = top_c_v / len(filtered_df) * 100
        sat_detail = ""
        if "satellite" in filtered_df.columns:
            sat_vc = filtered_df["satellite"].value_counts()
            sat_parts = [f"<strong>{k}</strong>: {v:,} ({v / len(filtered_df) * 100:.1f}%)" for k, v in sat_vc.items()]
            sat_detail = " Satellite split in this view — " + ", ".join(sat_parts) + "."
        count_desc = (
            f"Counts exact satellite observations across <strong>{charts._label(count_cat)}</strong> "
            f"(out of <strong>{len(filtered_df):,}</strong> filtered records). "
            f"<strong>{top_c_k}</strong> ranks #1 with <strong>{top_c_v:,}</strong> detections "
            f"(<strong>{top_c_pct:.1f}%</strong>).{sat_detail}"
        )
        _render_chart_with_desc(
            charts.plot_count_plot(
                filtered_df,
                cat_col=count_cat,
                hue_col="satellite" if "satellite" in filtered_df.columns else None,
            ),
            f"Chart 9 — Count Plot ({charts._label(count_cat)})",
            count_desc,
        )

        # Chart 10 — Violin Plot + Live Dynamic Description
        v_grp = filtered_df.groupby(violin_cat, observed=True)[violin_num].agg(["count", "median", "mean"]).sort_values("count", ascending=False).head(4)
        v_parts = [
            f"<strong>{idx}</strong> (n={int(row['count']):,}, median={row['median']:.1f}, mean={row['mean']:.1f})"
            for idx, row in v_grp.iterrows()
        ]
        violin_desc = (
            f"Combines probability density curves with internal quartile markers for "
            f"<strong>{charts._label(violin_num)}</strong> grouped by <strong>{charts._label(violin_cat)}</strong>. "
            f"Live group summary: " + "; ".join(v_parts) + "."
        )
        _render_chart_with_desc(
            charts.plot_violin_plot(filtered_df, cat_col=violin_cat, num_col=violin_num),
            f"Chart 10 — Violin Plot ({charts._label(violin_num)} by {charts._label(violin_cat)})",
            violin_desc,
        )

    # -----------------------------------------------------------------------
    # TAB 6: Bonus Geographic Satellite Footprint (Bubble Chart)
    # -----------------------------------------------------------------------
    with tab_bonus:
        if {"latitude", "longitude"}.issubset(filtered_df.columns):
            lat_min, lat_max = float(filtered_df["latitude"].min()), float(filtered_df["latitude"].max())
            lon_min, lon_max = float(filtered_df["longitude"].min()), float(filtered_df["longitude"].max())
            max_frp_row = filtered_df.loc[filtered_df["frp"].idxmax()] if "frp" in filtered_df.columns else filtered_df.iloc[0]
            hotspot_dt = max_frp_row[date_col].strftime("%d %b %Y") if (date_col and pd.notna(max_frp_row[date_col])) else "N/A"
            hotspot_reg = str(max_frp_row["region"]) if "region" in filtered_df.columns else "Pakistan"
            hotspot_frp = float(max_frp_row["frp"]) if "frp" in filtered_df.columns else 0.0
            map_desc = (
                f"Maps <strong>{len(filtered_df):,}</strong> filtered satellite hotspots spanning "
                f"<strong>{lat_min:.2f}°N – {lat_max:.2f}°N</strong> and "
                f"<strong>{lon_min:.2f}°E – {lon_max:.2f}°E</strong>, with bubble size scaled by Fire Radiative Power (MW). "
                f"In this filtered view, <strong>{kpis['top_region']}</strong> has the densest cluster, while the "
                f"single most intense hotspot occurred in <strong>{hotspot_reg}</strong> on "
                f"<strong>{hotspot_dt}</strong> ({hotspot_frp:.1f} MW at {float(max_frp_row['latitude']):.2f}°N, "
                f"{float(max_frp_row['longitude']):.2f}°E)."
            )
            _render_chart_with_desc(
                charts.plot_bubble_map(filtered_df),
                "Bonus Chart — Pakistan Satellite Thermal Footprint (Geographic Bubble Map)",
                map_desc,
            )
        else:
            st.info("Latitude and Longitude columns are required for the Geographic Bubble Map.")

    # -----------------------------------------------------------------------
    # TAB 7: Advanced Satellite Analytics (Seasonal, Diurnal Overpass & FRP Regimes)
    # -----------------------------------------------------------------------
    with tab_adv:
        # 1. Seasonal Analysis
        if "season" in filtered_df.columns and "frp" in filtered_df.columns:
            s_counts = filtered_df["season"].value_counts()
            top_s_k, top_s_v = str(s_counts.index[0]), int(s_counts.iloc[0])
            top_s_pct = top_s_v / len(filtered_df) * 100
            s_p90 = filtered_df.groupby("season", observed=True)["frp"].quantile(0.90)
            hi_p90_s = str(s_p90.idxmax())
            hi_p90_v = float(s_p90.max())
            seasonal_desc = (
                f"Compares MODIS thermal pixel volume (bars) against median and 90th-percentile Fire Radiative Power "
                f"(lines) across Pakistan's climate seasons. Under current filters, <strong>{top_s_k}</strong> records "
                f"the highest detection volume (<strong>{top_s_v:,}</strong> pixels, <strong>{top_s_pct:.1f}%</strong>), "
                f"while <strong>{hi_p90_s}</strong> exhibits the highest extreme-tail intensity (P90 FRP = "
                f"<strong>{hi_p90_v:.1f} MW</strong>)."
            )
            _render_chart_with_desc(
                charts.plot_seasonal_analysis(filtered_df),
                "Advanced Analysis A — Seasonal Activity & FRP Intensity Profile",
                seasonal_desc,
            )

        # 2. Satellite Overpass Diurnal Comparison (Terra vs. Aqua) + Telemetry Table
        if {"hour_pkt", "satellite"}.issubset(filtered_df.columns):
            peak_hr = int(filtered_df["hour_pkt"].value_counts().idxmax())
            peak_hr_cnt = int(filtered_df["hour_pkt"].value_counts().max())
            diurnal_desc = (
                f"Compares local-time (PKT, UTC+5) overpass detections between NASA's <strong>Terra</strong> "
                f"(late-morning &amp; late-evening sun-synchronous orbit) and <strong>Aqua</strong> (early-afternoon &amp; "
                f"post-midnight orbit). In this filtered view, detections peak during the "
                f"<strong>{peak_hr:02d}:00–{(peak_hr + 1) % 24:02d}:00 PKT</strong> window "
                f"(<strong>{peak_hr_cnt:,}</strong> thermal pixels)."
            )
            _render_chart_with_desc(
                charts.plot_satellite_diurnal_comparison(filtered_df),
                "Advanced Analysis B — Satellite Diurnal Overpass Comparison (Terra vs. Aqua)",
                diurnal_desc,
            )

            sat_table = filters.compute_satellite_summary(filtered_df)
            if not sat_table.empty:
                st.markdown("**Satellite-Wise Telemetry Summary (Filtered View)**")
                st.dataframe(sat_table, width="stretch", hide_index=True)
                st.markdown("")

        # 3. FRP Intensity Regime Analysis
        if {"frp_intensity_tier", "frp"}.issubset(filtered_df.columns):
            total_mw = float(filtered_df["frp"].sum())
            hi_ext = filtered_df[filtered_df["frp"] > 30.0]
            hi_ext_px_pct = len(hi_ext) / len(filtered_df) * 100
            hi_ext_mw_pct = (float(hi_ext["frp"].sum()) / total_mw * 100) if total_mw > 0 else 0.0
            regime_desc = (
                f"Contrasts each FRP intensity regime's share of total thermal pixels (teal) against its share of "
                f"total radiated power (orange; total = <strong>{total_mw:,.0f} MW</strong>). High &amp; Extreme "
                f"hotspots (&gt;30 MW) represent only <strong>{hi_ext_px_pct:.1f}%</strong> of detections in this view, "
                f"yet contribute <strong>{hi_ext_mw_pct:.1f}%</strong> of total radiated thermal energy."
            )
            _render_chart_with_desc(
                charts.plot_frp_intensity_regimes(filtered_df),
                "Advanced Analysis C — FRP Intensity Regimes (Pixel Share vs. Energy Share)",
                regime_desc,
            )

    # -----------------------------------------------------------------------
    # TAB 8: Data Cleaning Log & Filtered Records
    # -----------------------------------------------------------------------
    with tab_data:
        st.subheader("Pandas Data Cleaning & Preprocessing Summary")
        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Raw Rows</div>
                    <div class="kpi-value">{cleaning_report['raw_rows']:,}</div>
                    <div class="kpi-badge">Original CSV</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Raw Columns</div>
                    <div class="kpi-value">{cleaning_report['raw_columns']}</div>
                    <div class="kpi-badge">NASA FIRMS Schema</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Enriched Columns</div>
                    <div class="kpi-value">{cleaning_report['clean_columns']}</div>
                    <div class="kpi-badge accent">Cleaned &amp; Engineered</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Remaining Nulls</div>
                    <div class="kpi-value">{cleaning_report['clean_nulls']}</div>
                    <div class="kpi-badge">100% Clean</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for idx, step in enumerate(cleaning_report["steps"], start=1):
            st.markdown(f"{idx}. {step}")

        st.markdown("---")
        st.subheader(f"Filtered Satellite Records ({len(filtered_df):,} rows)")
        st.dataframe(filtered_df.head(250), width="stretch")
        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Filtered Data as CSV",
            data=csv_bytes,
            file_name="filtered_pakistan_satellite_fires.csv",
            mime="text/csv",
        )

    st.markdown("---")
    st.caption(
        "Data Source: NASA LANCE FIRMS (MODIS Collection 6.1 — Terra & Aqua Satellites, Pakistan 2025 Annual Archive) | "
        "Note: 2025 is NASA FIRMS's latest finalized annual country archive; 2026 annual CSV is published after year-end science validation. | "
        "License: NASA Open Data (Public Domain)"
    )


if __name__ == "__main__":
    main()
