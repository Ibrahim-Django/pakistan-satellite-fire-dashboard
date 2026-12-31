# 🛰️ Pakistan Satellite Active Fire & Thermal Anomaly Dashboard (NASA FIRMS MODIS 2025)

An end-to-end **Exploratory Data Analysis (EDA)** and interactive **Data Visualization Dashboard** built with **Python, Pandas, NumPy, Matplotlib, Seaborn, and Streamlit** to analyze satellite-detected thermal anomalies and active fires across Pakistan in 2025.

---

## 1. Dataset Source & License

| Field | Details |
| :--- | :--- |
| **Dataset Name** | NASA FIRMS MODIS Collection 6.1 — Annual Country Summary: Pakistan (2025) |
| **Original File** | `data/modis_2025_Pakistan.csv` (original filename preserved as downloaded) |
| **Source** | NASA LANCE FIRMS (Fire Information for Resource Management System) — Terra & Aqua MODIS Satellites |
| **Direct Source Link** | [https://firms.modaps.eosdis.nasa.gov/country/](https://firms.modaps.eosdis.nasa.gov/country/) (`https://firms.modaps.eosdis.nasa.gov/data/country/modis/2025/modis_2025_Pakistan.csv`) |
| **License** | **NASA Open Data Policy (Public Domain / Free to Use)** — attribution to NASA LANCE FIRMS |
| **Raw Dimensions** | **12,691 rows × 15 columns** (Full calendar year: `2025-01-01` to `2025-12-31`) |

---

## 2. Project Folder Structure

```text
pakistan_satellite_fire_dashboard/
├── .streamlit/
│   └── config.toml                 # Consistent Earth-Observation theme settings
├── data/
│   └── modis_2025_Pakistan.csv     # Original NASA FIRMS dataset (unmodified)
├── notebooks/
│   └── analysis.ipynb              # Step-by-step Exploratory Data Analysis (EDA)
├── app.py                          # Main Streamlit interactive dashboard
├── charts.py                       # All 10 required Matplotlib/Seaborn charts + Bonus Bubble Map
├── filters.py                      # Pandas cleaning, enrichment, KPIs & 6 linked filters
├── requirements.txt                # Python package dependencies
└── README.md                       # Project documentation & key insights
```

---

## 3. Installation & How to Run

### Prerequisites
- Python **3.10+** (tested on Python 3.14)

### Setup & Launch
```bash
# 1. Navigate to the project directory
cd pakistan_satellite_fire_dashboard

# 2. Install required Python packages
pip install -r requirements.txt

# 3. Launch the interactive Streamlit dashboard
streamlit run app.py
```

The dashboard will open automatically in your browser at `http://localhost:8501`.

### Deploy Online (GitHub + Streamlit Community Cloud)
1. Unzip `pakistan_satellite_fire_dashboard.zip` and upload the contents of the `pakistan_satellite_fire_dashboard/` folder (`app.py`, `charts.py`, `filters.py`, `requirements.txt`, `data/`, `notebooks/`, `.streamlit/`, `README.md`) to a **GitHub** repository.
2. Go to [https://share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **Create app**.
3. Select your repository, set **Main file path** to `app.py`, and click **Deploy**.
4. Your permanent public dashboard URL will be live in ~2 minutes (no API keys or extra secrets required).

> **Extensibility:** You can drop any other CSV file (including NASA FIRMS VIIRS or another country/year file with extra columns) into the `data/` folder and select it from the sidebar dropdown without rewriting the app.

---

## 4. Data Cleaning & Preprocessing (Pandas)

Implemented in `filters.py` (`load_and_clean_data`) and documented in `notebooks/analysis.ipynb`:
1. **Schema & Whitespace Standardization:** Trimmed column names and string fields, checked for exact duplicates (`0` found) and nulls.
2. **Date & Time Parsing (UTC → PKT):** Zero-padded raw integer `acq_time` (e.g., `529` → `05:29` UTC), parsed `acq_date`, and converted timestamps into **Pakistan Standard Time (PKT = UTC+5)** (`acq_datetime_pkt`, `hour_pkt`, `month_name`, `season`).
3. **Decoding Raw Satellite Codes:** Mapped `daynight` (`D`/`N`) to `Daytime Pass`/`Nighttime Pass` and numeric `type` (`0, 2, 3`) to official NASA FIRMS labels (`Presumed Vegetation Fire`, `Other Static Land Source`, `Offshore Detection`).
4. **Feature Engineering:**
   - Categorized `confidence` (0–100%) into NASA's `confidence_tier` (`Low <30%`, `Nominal 30–79%`, `High 80–100%`).
   - Converted Kelvin `brightness` to Celsius (`brightness_c`) and computed thermal contrast (`temp_anomaly_k = brightness - bright_t31`).
   - Classified `(latitude, longitude)` coordinates into approximate **Pakistan Regions** (`Punjab`, `Sindh`, `Khyber Pakhtunkhwa`, `Balochistan`, `Islamabad / Potohar`, `Gilgit-Baltistan & AJK`).
5. **Outlier Flagging:** Identified **1,017** extreme Fire Radiative Power (`frp`) IQR outliers above **33.4 MW** (`is_frp_outlier`), preserved for analysis and toggleable in the dashboard sidebar.

---

## 5. Dashboard Features

### All 10 Required Chart Types (Matplotlib & Seaborn) + Bonus & Advanced Analytics
Organized into sequential in-page sliding tabs (`Charts 1 → 10 + Bonus + Advanced Analytics + Cleaning & Data`):
1. **Pie Chart** — Proportional share by Confidence Tier / Satellite / Pass Period
2. **Histogram** — Frequency distribution with KDE, mean & median markers
3. **Line Chart** — Daily (with 7-day rolling mean), Weekly, or Monthly thermal pixel counts & mean FRP trend
4. **Bar Chart** — Mean numerical metric comparison across approximate Pakistan coordinate zones
5. **Scatter Plot** — Relationship between numerical features with OLS trendline & Pearson `r` badge
6. **Box Plot** — Spread, median, and outliers across coordinate zones
7. **Heatmap** — Pearson correlation matrix of satellite telemetry features
8. **Area Chart** — Cumulative MODIS thermal anomaly detections over 2025
9. **Count Plot** — Categorical frequency counts split by NASA Satellite (Terra vs. Aqua)
10. **Violin Plot** — Probability density distribution across orbital pass periods
- **Bonus — Geographic Bubble Chart:** Pakistan satellite thermal footprint (`Longitude × Latitude`, bubble size = `FRP`, color = `Region`) with major cities and Peak FRP hotspot annotated.
- **Advanced Satellite Analytics Tab:**
  - *Seasonal Activity & FRP Intensity Profile* (pixel volume vs. Median & P90 FRP across seasons)
  - *Satellite Diurnal Overpass Comparison* (Terra vs. Aqua by PKT hour + Satellite Telemetry Summary Table)
  - *FRP Intensity Regimes* (`Low <10 MW`, `Moderate 10–30 MW`, `High 30–100 MW`, `Extreme >100 MW` — pixel share vs. total radiated power share)

> **Scientific Note:** Each record represents a MODIS 1 km × 1 km active thermal anomaly pixel (active fires, agricultural residue burning, or static industrial heat sources), not a confirmed count of individual ground fire incidents. Region labels are approximate coordinate bounding zones.

### All 6 Globally Linked Filters (Sidebar)
1. **Date / Time Range Filter** (`acq_date`)
2. **Category Dropdown Filter** (`satellite`)
3. **Numerical Range Slider** (selectable numerical column, default `frp`)
4. **Multi-Select Filter** (`region`)
5. **Search / Text Keyword Filter** (matches across all text/categorical columns)
6. **Reset / Clear All Filters** (one-click reset to defaults)

Every filter updates all KPI cards and all 11 charts simultaneously.

---

## 6. Key Findings & Insights (2025 Pakistan MODIS Data)

- **Total Activity:** NASA's Terra and Aqua satellites recorded **12,691** thermal anomalies across Pakistan in 2025 (**58.9%** by **Aqua**, **41.1%** by **Terra**), with **92.3%** captured during daytime orbital passes.
- **Regional Concentration:** **Punjab** accounts for **47.0% (5,963)** of all detections, followed by **Sindh (25.2% / 3,200)** and **Khyber Pakhtunkhwa (21.7% / 2,750)**.
- **Sharp Seasonal & Monsoon Contrast:** Detections peak in **Winter (Jan–Feb: 4,787)**, **Pre-Monsoon Wheat Harvest (May: 1,494)**, and **Post-Monsoon Smog Season (Oct–Nov: 2,639)**, then collapse during the **Monsoon (Jul–Sep: only 193 detections / 1.5% of the year)**.
- **Frequency vs. Intensity:** Although Punjab has the highest fire count, **Balochistan (avg 20.03 MW)** and **Gilgit-Baltistan & AJK (avg 21.57 MW)** exhibit higher average Fire Radiative Power than Punjab (**14.83 MW**), reflecting fewer but more intense thermal events compared to widespread agricultural residue burning.
- **Right-Skewed Intensity:** Median FRP is **10.8 MW** (mean **15.86 MW**), while **1,017** extreme events exceed the 33.4 MW IQR fence, reaching a peak of **566.3 MW**.
