"""
Visualization module for the Pakistan Satellite Active Fire & Thermal Anomaly Dashboard.
Implements all 10 required Matplotlib & Seaborn chart types plus a Bonus Geographic Bubble Chart,
using a unified Earth-Observation color theme and large, high-DPI publication-ready sizing.
"""

from __future__ import annotations

from typing import Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Unified Earth-Observation / Thermal Satellite Color Palette
PRIMARY_TEAL = "#0F4C5C"
PRIMARY_ORANGE = "#E36414"
ACCENT_AMBER = "#FB8B24"
ACCENT_CRIMSON = "#9A031E"
ACCENT_MINT = "#2A9D8F"
ACCENT_PLUM = "#5F0F40"
NEUTRAL_SLATE = "#334155"

PALETTE = [
    PRIMARY_TEAL,
    PRIMARY_ORANGE,
    ACCENT_MINT,
    ACCENT_CRIMSON,
    ACCENT_AMBER,
    ACCENT_PLUM,
    "#3D5A80",
]

COLUMN_LABELS = {
    "brightness": "Brightness Temperature (K)",
    "bright_t31": "Channel 31 Brightness Temp (K)",
    "brightness_c": "Brightness Temperature (°C)",
    "temp_anomaly_k": "Thermal Anomaly ΔT (K)",
    "frp": "Fire Radiative Power — FRP (MW)",
    "confidence": "Detection Confidence (%)",
    "scan": "Along-Scan Pixel Size (km)",
    "track": "Along-Track Pixel Size (km)",
    "latitude": "Latitude (°N)",
    "longitude": "Longitude (°E)",
    "hour_pkt": "Acquisition Hour (PKT)",
    "region": "Approx. Region (Coord-Based)",
    "satellite": "NASA Satellite",
    "pass_period": "Orbital Pass Period",
    "confidence_tier": "Confidence Tier",
    "frp_intensity_tier": "FRP Intensity Regime",
    "source_type": "Thermal Source Type",
    "season": "Season",
    "month_name": "Month",
}


def _label(col: str) -> str:
    return COLUMN_LABELS.get(col, col.replace("_", " ").title())


def apply_chart_theme() -> None:
    """Apply consistent, crisp high-DPI Matplotlib & Seaborn styling across all figures."""
    sns.set_theme(
        style="whitegrid",
        rc={
            "figure.dpi": 140,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 1.0,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.75,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 10,
            "legend.title_fontsize": 10.5,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        },
    )


def _empty_figure(title: str, message: str = "No data matches the current filters.") -> plt.Figure:
    apply_chart_theme()
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=12, color=NEUTRAL_SLATE)
    ax.set_title(title, pad=14, color=PRIMARY_TEAL)
    ax.axis("off")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 1. PIE CHART — Proportional distribution of a category
# ---------------------------------------------------------------------------
def plot_pie_chart(df: pd.DataFrame, cat_col: str = "confidence_tier") -> plt.Figure:
    apply_chart_theme()
    title = f"1. Proportional Share by {_label(cat_col)}"
    if df.empty or cat_col not in df.columns:
        return _empty_figure(title)

    counts = df[cat_col].astype(str).value_counts()
    if len(counts) > 6:
        top5 = counts.iloc[:5]
        other = pd.Series({"Other": counts.iloc[5:].sum()})
        counts = pd.concat([top5, other])

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    colors = PALETTE[: len(counts)]
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=None,
        autopct=lambda pct: f"{pct:.1f}%" if pct >= 2.5 else "",
        startangle=135,
        colors=colors,
        pctdistance=0.75,
        wedgeprops={"edgecolor": "#FFFFFF", "linewidth": 2.0},
    )
    for autotext in autotexts:
        autotext.set_color("#FFFFFF")
        autotext.set_fontweight("bold")
        autotext.set_fontsize(10.5)

    legend_labels = [f"{k} — {v:,} ({v / counts.sum() * 100:.1f}%)" for k, v in counts.items()]
    ax.legend(
        wedges,
        legend_labels,
        title=_label(cat_col),
        loc="center left",
        bbox_to_anchor=(0.98, 0.5),
        frameon=True,
        facecolor="#F8FAFC",
    )
    ax.set_title(title, pad=16, color=PRIMARY_TEAL)
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. HISTOGRAM — Frequency distribution of a numerical column
# ---------------------------------------------------------------------------
def plot_histogram(df: pd.DataFrame, num_col: str = "brightness") -> plt.Figure:
    apply_chart_theme()
    title = f"2. Frequency Distribution of {_label(num_col)}"
    if df.empty or num_col not in df.columns:
        return _empty_figure(title)

    series = pd.to_numeric(df[num_col], errors="coerce").dropna()
    if series.empty:
        return _empty_figure(title)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    sns.histplot(
        series,
        bins=32,
        kde=len(series) > 5 and series.nunique() > 2,
        color=PRIMARY_TEAL,
        edgecolor="#FFFFFF",
        alpha=0.82,
        line_kws={"linewidth": 2.4, "color": PRIMARY_ORANGE},
        ax=ax,
    )
    mean_val = series.mean()
    median_val = series.median()
    ax.axvline(mean_val, color=ACCENT_CRIMSON, linestyle="--", linewidth=2.1, label=f"Mean: {mean_val:.1f}")
    ax.axvline(median_val, color=ACCENT_AMBER, linestyle="-.", linewidth=2.1, label=f"Median: {median_val:.1f}")

    ax.set_title(title, pad=14, color=PRIMARY_TEAL)
    ax.set_xlabel(_label(num_col))
    ax.set_ylabel("Number of Detections")
    ax.legend(frameon=True, facecolor="#F8FAFC")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. LINE CHART — Trend over time or sequence (Daily / Weekly / Monthly)
# ---------------------------------------------------------------------------
def plot_line_chart(
    df: pd.DataFrame,
    date_col: str = "acq_date",
    granularity: str = "Auto",
) -> plt.Figure:
    apply_chart_theme()
    title = "3. Temporal Trend of MODIS Thermal Anomaly Detections"
    if df.empty or date_col not in df.columns:
        return _empty_figure(title)

    temp = df.dropna(subset=[date_col]).copy()
    if temp.empty:
        return _empty_figure(title)

    span_days = (temp[date_col].max() - temp[date_col].min()).days
    gran_map = {"Daily": "D", "Weekly": "W", "Monthly": "ME"}
    if granularity in gran_map:
        freq = gran_map[granularity]
    else:
        freq = "ME" if span_days > 120 else ("W" if span_days > 35 else "D")
    freq_label = {"ME": "Monthly", "W": "Weekly", "D": "Daily"}[freq]

    indexed = temp.set_index(date_col)
    detections = indexed.resample(freq).size().rename("detections")
    if "frp" in indexed.columns:
        avg_frp = indexed["frp"].resample(freq).mean().rename("avg_frp")
        grouped = pd.concat([detections, avg_frp], axis=1).reset_index()
    else:
        grouped = detections.reset_index()
        grouped["avg_frp"] = np.nan

    fig, ax1 = plt.subplots(figsize=(10.8, 5.4))
    if freq == "D" and len(grouped) >= 14:
        grouped["rolling_7d"] = grouped["detections"].rolling(7, min_periods=1).mean()
        ax1.plot(
            grouped[date_col],
            grouped["detections"],
            color=PRIMARY_TEAL,
            alpha=0.35,
            linewidth=1.3,
            label="Daily Thermal Pixels",
        )
        ax1.plot(
            grouped[date_col],
            grouped["rolling_7d"],
            color=PRIMARY_TEAL,
            linewidth=2.6,
            label="7-Day Rolling Mean",
        )
    else:
        ax1.plot(
            grouped[date_col],
            grouped["detections"],
            color=PRIMARY_TEAL,
            marker="o",
            linewidth=2.6,
            markersize=6.5,
            label=f"{freq_label} Thermal Pixels",
        )
        ax1.fill_between(grouped[date_col], grouped["detections"], color=PRIMARY_TEAL, alpha=0.09)

    ax1.set_xlabel("Observation Date")
    ax1.set_ylabel("MODIS Thermal Pixels (Count)", color=PRIMARY_TEAL)
    ax1.tick_params(axis="y", labelcolor=PRIMARY_TEAL)
    max_det = max(float(grouped["detections"].max()), 1.0)
    ax1.set_ylim(0, max_det * 1.24)

    # Annotate peak detection point cleanly
    peak_idx = grouped["detections"].idxmax()
    peak_x = grouped.loc[peak_idx, date_col]
    peak_y = grouped.loc[peak_idx, "detections"]
    ax1.annotate(
        f"Peak: {int(peak_y):,}",
        xy=(peak_x, peak_y),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=9.5,
        fontweight="bold",
        color=PRIMARY_TEAL,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#F0FDFA", "ec": PRIMARY_TEAL, "alpha": 0.92},
    )

    if "frp" in temp.columns and grouped["avg_frp"].notna().any():
        ax2 = ax1.twinx()
        ax2.plot(
            grouped[date_col],
            grouped["avg_frp"],
            color=PRIMARY_ORANGE,
            linestyle="--",
            marker="s" if freq != "D" else None,
            linewidth=2.0 if freq != "D" else 1.5,
            markersize=5.2,
            alpha=0.92 if freq != "D" else 0.72,
            label="Mean FRP (MW)",
        )
        ax2.set_ylabel("Mean Fire Radiative Power (MW)", color=PRIMARY_ORANGE)
        ax2.tick_params(axis="y", labelcolor=PRIMARY_ORANGE)
        ax2.grid(False)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(
            lines1 + lines2,
            labels1 + labels2,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=3,
            frameon=True,
            facecolor="#F8FAFC",
        )
    else:
        ax1.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            frameon=True,
            facecolor="#F8FAFC",
        )

    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y" if span_days > 60 else "%d %b"))
    plt.setp(ax1.get_xticklabels(), rotation=22, ha="right")
    ax1.set_title(
        f"3. {freq_label} MODIS Thermal Anomaly Detections & Mean FRP (n = {len(temp):,} pixels)",
        pad=24,
        color=PRIMARY_TEAL,
    )
    sns.despine(ax=ax1, right=False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. BAR CHART — Comparison of values across categories
# ---------------------------------------------------------------------------
def plot_bar_chart(
    df: pd.DataFrame,
    cat_col: str = "region",
    num_col: str = "frp",
) -> plt.Figure:
    apply_chart_theme()
    title = f"4. Average {_label(num_col)} by {_label(cat_col)}"
    if df.empty or cat_col not in df.columns or num_col not in df.columns:
        return _empty_figure(title)

    agg = (
        df.groupby(cat_col, observed=True)[num_col]
        .mean()
        .dropna()
        .sort_values(ascending=True)
    )
    if agg.empty:
        return _empty_figure(title)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    colors = [PRIMARY_ORANGE if i == len(agg) - 1 else PRIMARY_TEAL for i in range(len(agg))]
    bars = ax.barh(agg.index.astype(str), agg.values, color=colors, edgecolor="#FFFFFF", height=0.62)

    max_val = agg.max() if agg.max() > 0 else 1.0
    for bar, val in zip(bars, agg.values):
        ax.text(
            val + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}",
            va="center",
            ha="left",
            fontsize=10.5,
            fontweight="bold",
            color=NEUTRAL_SLATE,
        )

    ax.set_xlim(0, max_val * 1.16)
    ax.set_title(title, pad=14, color=PRIMARY_TEAL)
    ax.set_xlabel(f"Mean {_label(num_col)}")
    ax.set_ylabel(_label(cat_col))
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. SCATTER PLOT — Relationship between two numerical variables
# ---------------------------------------------------------------------------
def plot_scatter_plot(
    df: pd.DataFrame,
    x_col: str = "brightness",
    y_col: str = "frp",
    hue_col: Optional[str] = "satellite",
) -> plt.Figure:
    apply_chart_theme()
    title = f"5. {_label(x_col)} vs {_label(y_col)}"
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return _empty_figure(title)

    plot_df = df.sample(n=min(len(df), 3500), random_state=42) if len(df) > 3500 else df
    use_hue = hue_col if (hue_col and hue_col in plot_df.columns and plot_df[hue_col].nunique() <= 8) else None

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    sns.scatterplot(
        data=plot_df,
        x=x_col,
        y=y_col,
        hue=use_hue,
        palette=PALETTE[: plot_df[use_hue].nunique()] if use_hue else None,
        color=None if use_hue else PRIMARY_TEAL,
        alpha=0.58,
        s=40,
        edgecolor="none",
        ax=ax,
    )
    # Add subtle OLS trendline & Pearson r statistical badge when valid
    valid_xy = df[[x_col, y_col]].dropna()
    if len(valid_xy) >= 10 and valid_xy[x_col].nunique() > 1 and valid_xy[y_col].nunique() > 1:
        r_val = float(valid_xy[x_col].corr(valid_xy[y_col]))
        slope, intercept = np.polyfit(valid_xy[x_col], valid_xy[y_col], 1)
        x_line = np.linspace(valid_xy[x_col].min(), valid_xy[x_col].max(), 100)
        ax.plot(x_line, slope * x_line + intercept, color=ACCENT_CRIMSON, linestyle="--", linewidth=1.8, alpha=0.85, label="Linear Trend")
        ax.text(
            0.02,
            0.94,
            f"Pearson r = {r_val:+.2f}  |  n = {len(valid_xy):,} pixels",
            transform=ax.transAxes,
            fontsize=9.5,
            fontweight="bold",
            color=NEUTRAL_SLATE,
            bbox={"boxstyle": "round,pad=0.35", "fc": "#F8FAFC", "ec": "#CBD5E1", "alpha": 0.94},
        )
    ax.set_title(title, pad=14, color=PRIMARY_TEAL)
    ax.set_xlabel(_label(x_col))
    ax.set_ylabel(_label(y_col))
    if use_hue or len(valid_xy) >= 10:
        ax.legend(title=_label(use_hue) if use_hue else None, frameon=True, facecolor="#F8FAFC", loc="lower right")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. BOX PLOT — Spread, median, and outliers
# ---------------------------------------------------------------------------
def plot_box_plot(
    df: pd.DataFrame,
    cat_col: str = "region",
    num_col: str = "brightness",
) -> plt.Figure:
    apply_chart_theme()
    title = f"6. Spread & Outliers of {_label(num_col)} across {_label(cat_col)}"
    if df.empty or cat_col not in df.columns or num_col not in df.columns:
        return _empty_figure(title)

    order = df[cat_col].astype(str).value_counts().index.tolist()[:7]
    sub = df[df[cat_col].astype(str).isin(order)]

    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    sns.boxplot(
        data=sub,
        x=cat_col,
        y=num_col,
        order=order,
        hue=cat_col,
        hue_order=order,
        palette=PALETTE[: len(order)],
        legend=False,
        width=0.56,
        fliersize=3.8,
        flierprops={"marker": "o", "alpha": 0.45, "markerfacecolor": ACCENT_CRIMSON},
        ax=ax,
    )
    ax.set_title(title, pad=14, color=PRIMARY_TEAL)
    ax.set_xlabel(_label(cat_col))
    ax.set_ylabel(_label(num_col))
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 7. HEATMAP — Correlation matrix of numerical features
# ---------------------------------------------------------------------------
def plot_heatmap(df: pd.DataFrame, numeric_cols: Optional[list[str]] = None) -> plt.Figure:
    apply_chart_theme()
    title = "7. Feature Correlation Matrix (Satellite Telemetry)"
    if df.empty:
        return _empty_figure(title)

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
    if numeric_cols:
        cols = [c for c in preferred if c in numeric_cols] + [
            c for c in numeric_cols if c not in preferred
        ]
    else:
        cols = [c for c in preferred if c in df.columns]

    cols = [c for c in cols if c in df.columns and df[c].nunique(dropna=True) > 1][:9]
    if len(cols) < 2:
        return _empty_figure(title, "At least two varying numeric columns are needed for correlation.")

    corr = df[cols].corr(numeric_only=True)
    short_labels = [c.replace("_", "\n") for c in corr.columns]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdYlBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.8,
        linecolor="#FFFFFF",
        cbar_kws={"shrink": 0.84, "label": "Pearson r"},
        xticklabels=short_labels,
        yticklabels=short_labels,
        annot_kws={"size": 10},
        ax=ax,
    )
    ax.set_title(title, pad=14, color=PRIMARY_TEAL)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 8. AREA CHART — Cumulative trend over time
# ---------------------------------------------------------------------------
def plot_area_chart(df: pd.DataFrame, date_col: str = "acq_date") -> plt.Figure:
    apply_chart_theme()
    title = "8. Cumulative Satellite Detections Over Time"
    if df.empty or date_col not in df.columns:
        return _empty_figure(title)

    daily = (
        df.dropna(subset=[date_col])
        .groupby(date_col)
        .size()
        .sort_index()
        .cumsum()
    )
    if daily.empty:
        return _empty_figure(title)

    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    ax.fill_between(daily.index, daily.values, color=ACCENT_MINT, alpha=0.32)
    ax.plot(daily.index, daily.values, color=PRIMARY_TEAL, linewidth=2.6, label="Cumulative Detections")

    ax.scatter([daily.index[-1]], [daily.values[-1]], color=PRIMARY_ORANGE, s=68, zorder=5)
    ax.annotate(
        f"Total: {daily.values[-1]:,}",
        xy=(daily.index[-1], daily.values[-1]),
        xytext=(-90, -22),
        textcoords="offset points",
        fontsize=10.5,
        fontweight="bold",
        color=PRIMARY_ORANGE,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#FFF7ED", "ec": PRIMARY_ORANGE},
    )

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.get_xticklabels(), rotation=22, ha="right")
    ax.set_title(title, pad=14, color=PRIMARY_TEAL)
    ax.set_xlabel("Observation Date")
    ax.set_ylabel("Cumulative Detection Count")
    ax.legend(loc="upper left", frameon=True, facecolor="#F8FAFC")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 9. COUNT PLOT — Frequency of categorical values
# ---------------------------------------------------------------------------
def plot_count_plot(
    df: pd.DataFrame,
    cat_col: str = "region",
    hue_col: Optional[str] = "satellite",
) -> plt.Figure:
    apply_chart_theme()
    title = f"9. Detection Frequency by {_label(cat_col)}"
    if df.empty or cat_col not in df.columns:
        return _empty_figure(title)

    order = df[cat_col].astype(str).value_counts().index.tolist()[:8]
    sub = df[df[cat_col].astype(str).isin(order)]
    use_hue = hue_col if (hue_col and hue_col in sub.columns and hue_col != cat_col and sub[hue_col].nunique() <= 5) else None

    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    sns.countplot(
        data=sub,
        y=cat_col,
        order=order,
        hue=use_hue,
        palette=PALETTE[: sub[use_hue].nunique()] if use_hue else None,
        color=None if use_hue else PRIMARY_TEAL,
        edgecolor="#FFFFFF",
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=4, fontsize=9.5, color=NEUTRAL_SLATE)

    ax.set_title(title + (f" (Split by {_label(use_hue)})" if use_hue else ""), pad=14, color=PRIMARY_TEAL)
    ax.set_xlabel("Number of Satellite Detections")
    ax.set_ylabel(_label(cat_col))
    if use_hue:
        ax.legend(title=_label(use_hue), frameon=True, facecolor="#F8FAFC", loc="lower right")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 10. VIOLIN PLOT — Distribution and probability density
# ---------------------------------------------------------------------------
def plot_violin_plot(
    df: pd.DataFrame,
    cat_col: str = "pass_period",
    num_col: str = "confidence",
) -> plt.Figure:
    apply_chart_theme()
    title = f"10. Probability Density of {_label(num_col)} by {_label(cat_col)}"
    if df.empty or cat_col not in df.columns or num_col not in df.columns:
        return _empty_figure(title)

    order = df[cat_col].astype(str).value_counts().index.tolist()[:6]
    sub = df[df[cat_col].astype(str).isin(order)]
    if len(sub) < 3:
        return _empty_figure(title, "Not enough observations to estimate density.")

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    sns.violinplot(
        data=sub,
        x=cat_col,
        y=num_col,
        order=order,
        hue=cat_col,
        hue_order=order,
        palette=PALETTE[: len(order)],
        legend=False,
        inner="quartile",
        cut=0,
        linewidth=1.3,
        ax=ax,
    )
    ax.set_title(title, pad=14, color=PRIMARY_TEAL)
    ax.set_xlabel(_label(cat_col))
    ax.set_ylabel(_label(num_col))
    plt.setp(ax.get_xticklabels(), rotation=14, ha="right")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# BONUS: GEOGRAPHIC BUBBLE CHART — Pakistan Satellite Thermal Footprint
# ---------------------------------------------------------------------------
def plot_bubble_map(df: pd.DataFrame) -> plt.Figure:
    apply_chart_theme()
    title = "Bonus: Pakistan Satellite Thermal Footprint (Bubble Size = FRP)"
    if df.empty or not {"longitude", "latitude"}.issubset(df.columns):
        return _empty_figure(title)

    plot_df = df.sample(n=min(len(df), 4000), random_state=42) if len(df) > 4000 else df
    hue_col = "region" if "region" in plot_df.columns else None
    size_col = "frp" if "frp" in plot_df.columns else None

    fig, ax = plt.subplots(figsize=(11.0, 6.2))
    sns.scatterplot(
        data=plot_df,
        x="longitude",
        y="latitude",
        hue=hue_col,
        size=size_col,
        sizes=(24, 340),
        palette=PALETTE[: plot_df[hue_col].nunique()] if hue_col else None,
        alpha=0.60,
        edgecolor="#FFFFFF",
        linewidth=0.35,
        ax=ax,
    )
    cities = {
        "Islamabad": (73.0479, 33.6844),
        "Lahore": (74.3587, 31.5204),
        "Karachi": (67.0011, 24.8607),
        "Peshawar": (71.5249, 34.0151),
        "Quetta": (66.9750, 30.1798),
        "Multan": (71.5249, 30.1575),
    }
    for city, (lon, lat) in cities.items():
        ax.scatter(lon, lat, marker="^", s=60, color="#111827", zorder=6)
        ax.annotate(
            city,
            xy=(lon, lat),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=9.5,
            fontweight="bold",
            color="#111827",
        )

    # Highlight the single highest-FRP thermal hotspot in the filtered view
    if "frp" in df.columns and not df.empty:
        peak_row = df.loc[df["frp"].idxmax()]
        ax.scatter(
            peak_row["longitude"],
            peak_row["latitude"],
            marker="*",
            s=230,
            color=ACCENT_CRIMSON,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            zorder=8,
        )
        ax.annotate(
            f"Peak FRP: {peak_row['frp']:.1f} MW",
            xy=(peak_row["longitude"], peak_row["latitude"]),
            xytext=(10, -14),
            textcoords="offset points",
            fontsize=9.2,
            fontweight="bold",
            color=ACCENT_CRIMSON,
            bbox={"boxstyle": "round,pad=0.28", "fc": "#FFF1F2", "ec": ACCENT_CRIMSON, "alpha": 0.94},
            arrowprops={"arrowstyle": "->", "color": ACCENT_CRIMSON, "lw": 1.2},
            zorder=9,
        )

    ax.set_title(f"{title} (n = {len(df):,} MODIS pixels)", pad=14, color=PRIMARY_TEAL)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, facecolor="#F8FAFC", fontsize=9.2)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# ADVANCED ANALYTICS A: Seasonal Activity & FRP Intensity Profile
# ---------------------------------------------------------------------------
def plot_seasonal_analysis(df: pd.DataFrame) -> plt.Figure:
    apply_chart_theme()
    title = "Seasonal Thermal Anomaly Volume & FRP Intensity Profile"
    if df.empty or "season" not in df.columns or "frp" not in df.columns:
        return _empty_figure(title)

    season_order = ["Winter", "Spring", "Pre-Monsoon Summer", "Monsoon", "Post-Monsoon (Smog)"]
    present = [s for s in season_order if s in df["season"].values]
    if not present:
        return _empty_figure(title)

    agg = (
        df.groupby("season", observed=True)["frp"]
        .agg(pixels="size", median_frp="median", p90_frp=lambda s: s.quantile(0.90))
        .reindex(present)
    )

    fig, ax1 = plt.subplots(figsize=(10.8, 5.4))
    x = np.arange(len(present))
    bars = ax1.bar(x, agg["pixels"], width=0.52, color=PRIMARY_TEAL, alpha=0.86, edgecolor="#FFFFFF", label="MODIS Thermal Pixels")
    for bar, val in zip(bars, agg["pixels"]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(agg["pixels"].max() * 0.02, 1),
            f"{int(val):,}",
            ha="center",
            va="bottom",
            fontsize=9.8,
            fontweight="bold",
            color=PRIMARY_TEAL,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(present, rotation=12, ha="right")
    ax1.set_ylabel("MODIS Thermal Pixels (Count)", color=PRIMARY_TEAL)
    ax1.tick_params(axis="y", labelcolor=PRIMARY_TEAL)
    ax1.set_ylim(0, max(float(agg["pixels"].max()) * 1.22, 1.0))

    ax2 = ax1.twinx()
    ax2.plot(x, agg["median_frp"], color=PRIMARY_ORANGE, marker="o", linewidth=2.4, markersize=7, label="Median FRP (MW)")
    ax2.plot(x, agg["p90_frp"], color=ACCENT_CRIMSON, marker="D", linestyle="--", linewidth=2.0, markersize=6, label="90th Percentile FRP (MW)")
    ax2.set_ylabel("Fire Radiative Power (MW)", color=PRIMARY_ORANGE)
    ax2.tick_params(axis="y", labelcolor=PRIMARY_ORANGE)
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, facecolor="#F8FAFC")
    ax1.set_title(f"{title} (n = {len(df):,} pixels)", pad=24, color=PRIMARY_TEAL)
    sns.despine(ax=ax1, right=False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# ADVANCED ANALYTICS B: Satellite Diurnal Overpass Comparison (PKT Hour)
# ---------------------------------------------------------------------------
def plot_satellite_diurnal_comparison(df: pd.DataFrame) -> plt.Figure:
    apply_chart_theme()
    title = "Satellite Overpass Cycle: Terra vs. Aqua Detections by Local Hour (PKT)"
    if df.empty or not {"hour_pkt", "satellite"}.issubset(df.columns):
        return _empty_figure(title)

    hourly = (
        df.groupby(["hour_pkt", "satellite"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(range(24), fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    sat_colors = {"Aqua": PRIMARY_TEAL, "Terra": PRIMARY_ORANGE}
    width = 0.42
    hours = np.arange(24)
    sats = list(hourly.columns)
    for i, sat in enumerate(sats):
        offset = (i - (len(sats) - 1) / 2) * width
        ax.bar(
            hours + offset,
            hourly[sat].values,
            width=width,
            color=sat_colors.get(sat, PALETTE[i % len(PALETTE)]),
            alpha=0.88,
            edgecolor="#FFFFFF",
            label=f"NASA {sat}",
        )

    ax.set_xticks(hours)
    ax.set_xticklabels([f"{h:02d}:00" for h in hours], rotation=45, ha="right", fontsize=8.8)
    ax.set_xlabel("Local Acquisition Hour (Pakistan Standard Time, UTC+5)")
    ax.set_ylabel("MODIS Thermal Pixels (Count)")
    ax.set_title(f"{title} (n = {len(df):,} pixels)", pad=14, color=PRIMARY_TEAL)
    ax.legend(title="Satellite", frameon=True, facecolor="#F8FAFC")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# ADVANCED ANALYTICS C: FRP Intensity Regime — Pixel Share vs Energy Share
# ---------------------------------------------------------------------------
def plot_frp_intensity_regimes(df: pd.DataFrame) -> plt.Figure:
    apply_chart_theme()
    title = "FRP Intensity Regimes: Share of Detections vs. Share of Total Radiated Power"
    if df.empty or not {"frp_intensity_tier", "frp"}.issubset(df.columns):
        return _empty_figure(title)

    tier_order = ["Low (<10 MW)", "Moderate (10-30 MW)", "High (30-100 MW)", "Extreme (>100 MW)"]
    present = [t for t in tier_order if t in df["frp_intensity_tier"].values]
    if not present:
        return _empty_figure(title)

    agg = (
        df.groupby("frp_intensity_tier", observed=True)["frp"]
        .agg(pixels="size", total_mw="sum")
        .reindex(present)
    )
    total_pixels = agg["pixels"].sum()
    total_mw = agg["total_mw"].sum()
    agg["pixel_pct"] = (agg["pixels"] / total_pixels * 100) if total_pixels > 0 else 0.0
    agg["energy_pct"] = (agg["total_mw"] / total_mw * 100) if total_mw > 0 else 0.0

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(present))
    w = 0.36
    b1 = ax.bar(x - w / 2, agg["pixel_pct"], width=w, color=PRIMARY_TEAL, edgecolor="#FFFFFF", label="% of Thermal Pixels")
    b2 = ax.bar(x + w / 2, agg["energy_pct"], width=w, color=PRIMARY_ORANGE, edgecolor="#FFFFFF", label="% of Total Radiated Power (MW)")

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=PRIMARY_TEAL)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=PRIMARY_ORANGE)

    ax.set_xticks(x)
    ax.set_xticklabels(present)
    ax.set_ylim(0, max(agg["pixel_pct"].max(), agg["energy_pct"].max()) * 1.2)
    ax.set_xlabel("Fire Radiative Power (FRP) Intensity Tier")
    ax.set_ylabel("Percentage Share (%)")
    ax.set_title(f"{title} (Total: {total_mw:,.0f} MW)", pad=14, color=PRIMARY_TEAL)
    ax.legend(frameon=True, facecolor="#F8FAFC")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig
