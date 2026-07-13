"""
Streamlit Dashboard — End-to-End Sales Forecasting & Demand Intelligence System
Task 7 deliverable.

Run locally with:
    streamlit run app.py

Requires train.csv (the Superstore Sales dataset) in the same folder.
"""

import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Sales Forecasting & Demand Intelligence",
    page_icon="📊",
    layout="wide",
)

# ============================================================
# DATA LOADING & PREP  (cached so the app stays fast)
# ============================================================

@st.cache_data
def load_data():
    df = pd.read_csv("train.csv", encoding="latin1")
    df.columns = df.columns.str.strip()

    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True, errors="coerce")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Order Date"]).drop_duplicates()

    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Quarter"] = df["Order Date"].dt.quarter

    return df


@st.cache_data
def get_monthly_series(_df, column=None, value=None):
    subset = _df if column is None else _df[_df[column] == value]
    return subset.set_index("Order Date").resample("MS")["Sales"].sum()


@st.cache_data
def get_weekly_series(_df):
    weekly = (
        _df.set_index("Order Date")
        .resample("W")["Sales"]
        .sum()
        .reset_index()
        .rename(columns={"Order Date": "Week_Start", "Sales": "Total_Sales"})
    )
    return weekly


# ============================================================
# MODELING HELPERS
# ============================================================

SARIMA_ORDER = (1, 1, 1)
SARIMA_SEASONAL_ORDER = (1, 1, 1, 12)


@st.cache_data
def sarima_forecast_with_metrics(series, horizon):
    """Fit SARIMA on all but the last 3 months (for scoring), then refit on
    the full series to produce the actual forward-looking forecast."""
    if len(series) < 15:
        return None, None, None, None

    test_len = 3
    train = series.iloc[:-test_len]
    test = series.iloc[-test_len:]

    eval_model = SARIMAX(
        train, order=SARIMA_ORDER, seasonal_order=SARIMA_SEASONAL_ORDER,
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False)
    test_pred = eval_model.get_forecast(steps=test_len).predicted_mean

    mae = mean_absolute_error(test, test_pred)
    rmse = np.sqrt(mean_squared_error(test, test_pred))

    full_model = SARIMAX(
        series, order=SARIMA_ORDER, seasonal_order=SARIMA_SEASONAL_ORDER,
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False)
    forecast_obj = full_model.get_forecast(steps=horizon)
    forecast = forecast_obj.predicted_mean
    conf_int = forecast_obj.conf_int()

    return forecast, conf_int, mae, rmse


@st.cache_data
def run_anomaly_detection(_df):
    weekly = get_weekly_series(_df)

    weekly["Rolling_Mean_4"] = weekly["Total_Sales"].rolling(4, min_periods=1).mean()
    weekly["Rolling_Std_4"] = weekly["Total_Sales"].rolling(4, min_periods=1).std().fillna(0)

    iso = IsolationForest(contamination=0.05, random_state=42)
    weekly["Anomaly_IF"] = iso.fit_predict(
        weekly[["Total_Sales", "Rolling_Mean_4", "Rolling_Std_4"]]
    )
    weekly["Anomaly_IF"] = weekly["Anomaly_IF"].map({1: False, -1: True})

    weekly["Z_Score"] = np.where(
        weekly["Rolling_Std_4"] > 0,
        (weekly["Total_Sales"] - weekly["Rolling_Mean_4"]) / weekly["Rolling_Std_4"],
        0,
    )
    weekly["Anomaly_Z"] = weekly["Z_Score"].abs() > 2

    return weekly


@st.cache_data
def run_clustering(_df, k=4):
    subcat_col = "Sub-Category" if "Sub-Category" in _df.columns else "Sub Category"

    total_sales = _df.groupby(subcat_col)["Sales"].sum().rename("Total_Sales_Volume")
    avg_order_value = _df.groupby(subcat_col)["Sales"].mean().rename("Avg_Order_Value")

    monthly_by_subcat = (
        _df.set_index("Order Date").groupby(subcat_col).resample("MS")["Sales"].sum().reset_index()
    )
    volatility = monthly_by_subcat.groupby(subcat_col)["Sales"].std().rename("Sales_Volatility")

    yearly = _df.groupby([subcat_col, "Year"])["Sales"].sum().reset_index()

    def yoy_growth(group):
        group = group.sort_values("Year")
        if len(group) < 2 or group["Sales"].iloc[0] == 0:
            return np.nan
        n = group["Year"].iloc[-1] - group["Year"].iloc[0]
        if n == 0:
            return np.nan
        return ((group["Sales"].iloc[-1] / group["Sales"].iloc[0]) ** (1 / n) - 1) * 100

    growth = yearly.groupby(subcat_col).apply(yoy_growth).rename("YoY_Growth_Rate_%")

    features = pd.concat([total_sales, growth, volatility, avg_order_value], axis=1).dropna()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    features["Cluster"] = kmeans.fit_predict(X_scaled)

    profile = features.groupby("Cluster")[
        ["Total_Sales_Volume", "YoY_Growth_Rate_%", "Sales_Volatility", "Avg_Order_Value"]
    ].mean()

    vol_med, growth_med, volat_med = (
        profile["Total_Sales_Volume"].median(),
        profile["YoY_Growth_Rate_%"].median(),
        profile["Sales_Volatility"].median(),
    )

    def label_cluster(row):
        high_volume = row["Total_Sales_Volume"] >= vol_med
        high_growth = row["YoY_Growth_Rate_%"] >= growth_med
        high_volatility = row["Sales_Volatility"] >= volat_med
        if high_volume and not high_volatility:
            return "High Volume, Stable Demand"
        elif not high_volume and high_volatility:
            return "Low Volume, High Volatility"
        elif high_growth:
            return "Growing Demand"
        return "Declining Demand"

    profile["Label"] = profile.apply(label_cluster, axis=1)
    label_map = profile["Label"].to_dict()
    features["Cluster_Label"] = features["Cluster"].map(label_map)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    features["PCA_1"], features["PCA_2"] = coords[:, 0], coords[:, 1]

    return features.reset_index().rename(columns={"index": subcat_col})


# ============================================================
# LOAD DATA
# ============================================================

try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "Could not find `train.csv`. Place the Superstore Sales dataset "
        "in the same folder as this app and restart."
    )
    st.stop()

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("📊 Sales Intelligence")
page = st.sidebar.radio(
    "Navigate",
    ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"],
)

# ============================================================
# PAGE 1 — SALES OVERVIEW DASHBOARD
# ============================================================

if page == "Sales Overview":
    st.title("Sales Overview Dashboard")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Sales", f"${df['Sales'].sum():,.0f}")
    col2.metric("Total Orders", f"{df['Order ID'].nunique():,}")
    col3.metric("Date Range", f"{df['Order Date'].dt.year.min()}–{df['Order Date'].dt.year.max()}")

    st.subheader("Total Sales by Year")
    yearly_sales = df.groupby("Year")["Sales"].sum().reset_index()
    fig_year = px.bar(yearly_sales, x="Year", y="Sales", text_auto=".2s")
    st.plotly_chart(fig_year, use_container_width=True)

    st.subheader("Monthly Sales Trend")
    monthly = get_monthly_series(df).reset_index()
    monthly.columns = ["Month", "Sales"]
    fig_trend = px.line(monthly, x="Month", y="Sales", markers=True)
    st.plotly_chart(fig_trend, use_container_width=True)

    st.subheader("Sales by Region & Category")
    c1, c2 = st.columns(2)
    with c1:
        region_filter = st.multiselect(
            "Filter by Region", df["Region"].unique(), default=list(df["Region"].unique())
        )
    with c2:
        category_filter = st.multiselect(
            "Filter by Category", df["Category"].unique(), default=list(df["Category"].unique())
        )

    filtered = df[df["Region"].isin(region_filter) & df["Category"].isin(category_filter)]
    breakdown = filtered.groupby(["Region", "Category"])["Sales"].sum().reset_index()
    fig_breakdown = px.bar(
        breakdown, x="Region", y="Sales", color="Category", barmode="group"
    )
    st.plotly_chart(fig_breakdown, use_container_width=True)

# ============================================================
# PAGE 2 — FORECAST EXPLORER
# ============================================================

elif page == "Forecast Explorer":
    st.title("Forecast Explorer")
    st.caption("Forecasts are generated with the SARIMA model selected in Task 3.")

    col1, col2 = st.columns(2)
    with col1:
        dim_type = st.selectbox("Forecast by", ["Category", "Region"])
    with col2:
        dim_value = st.selectbox(f"Select {dim_type}", sorted(df[dim_type].unique()))

    horizon = st.slider("Forecast horizon (months ahead)", 1, 3, 3)

    series = get_monthly_series(df, dim_type, dim_value)

    with st.spinner("Fitting SARIMA model..."):
        forecast, conf_int, mae, rmse = sarima_forecast_with_metrics(series, horizon)

    if forecast is None:
        st.warning("Not enough history in this segment to fit a reliable model.")
    else:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=series.index, y=series.values, name="Historical", mode="lines"))
        fig.add_trace(go.Scatter(x=forecast.index, y=forecast.values, name="Forecast",
                                  mode="lines+markers", line=dict(color="firebrick")))
        fig.add_trace(go.Scatter(
            x=list(conf_int.index) + list(conf_int.index[::-1]),
            y=list(conf_int.iloc[:, 1]) + list(conf_int.iloc[:, 0][::-1]),
            fill="toself", fillcolor="rgba(178,34,34,0.15)",
            line=dict(color="rgba(255,255,255,0)"), name="95% CI",
        ))
        fig.update_layout(title=f"{dim_value} — {horizon}-Month Forecast")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Model Accuracy (evaluated on last 3 historical months)")
        c1, c2 = st.columns(2)
        c1.metric("MAE", f"${mae:,.0f}")
        c2.metric("RMSE", f"${rmse:,.0f}")

        st.subheader("Forecast Table")
        st.dataframe(
            forecast.rename("Forecasted Sales").reset_index().rename(columns={"index": "Month"}),
            use_container_width=True,
        )

# ============================================================
# PAGE 3 — ANOMALY REPORT
# ============================================================

elif page == "Anomaly Report":
    st.title("Anomaly Report")

    with st.spinner("Running anomaly detection..."):
        anomaly_df = run_anomaly_detection(df)

    st.subheader("Weekly Sales with Detected Anomalies")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=anomaly_df["Week_Start"], y=anomaly_df["Total_Sales"],
        name="Weekly Sales", mode="lines", line=dict(color="steelblue"),
    ))
    if_anomalies = anomaly_df[anomaly_df["Anomaly_IF"]]
    fig.add_trace(go.Scatter(
        x=if_anomalies["Week_Start"], y=if_anomalies["Total_Sales"],
        name="Isolation Forest Anomaly", mode="markers",
        marker=dict(color="red", size=10),
    ))
    z_anomalies = anomaly_df[anomaly_df["Anomaly_Z"]]
    fig.add_trace(go.Scatter(
        x=z_anomalies["Week_Start"], y=z_anomalies["Total_Sales"],
        name="Z-Score Anomaly", mode="markers",
        marker=dict(color="orange", symbol="triangle-up", size=10),
    ))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Detected Anomaly Weeks")
    method_filter = st.radio("Show anomalies from", ["Either method", "Both methods", "Isolation Forest only", "Z-Score only"])

    if method_filter == "Either method":
        table = anomaly_df[anomaly_df["Anomaly_IF"] | anomaly_df["Anomaly_Z"]]
    elif method_filter == "Both methods":
        table = anomaly_df[anomaly_df["Anomaly_IF"] & anomaly_df["Anomaly_Z"]]
    elif method_filter == "Isolation Forest only":
        table = anomaly_df[anomaly_df["Anomaly_IF"]]
    else:
        table = anomaly_df[anomaly_df["Anomaly_Z"]]

    st.dataframe(
        table[["Week_Start", "Total_Sales", "Anomaly_IF", "Anomaly_Z", "Z_Score"]]
        .rename(columns={"Week_Start": "Week", "Total_Sales": "Sales ($)"})
        .round(2),
        use_container_width=True,
    )

# ============================================================
# PAGE 4 — PRODUCT DEMAND SEGMENTS
# ============================================================

elif page == "Product Demand Segments":
    st.title("Product Demand Segments")

    with st.spinner("Running clustering..."):
        clusters = run_clustering(df)

    subcat_col = clusters.columns[0]

    st.subheader("Cluster Visualization (PCA-reduced)")
    fig = px.scatter(
        clusters, x="PCA_1", y="PCA_2", color="Cluster_Label",
        text=subcat_col, hover_data=["Total_Sales_Volume", "YoY_Growth_Rate_%", "Sales_Volatility"],
    )
    fig.update_traces(textposition="top center", marker=dict(size=14))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sub-Categories by Demand Cluster")
    st.dataframe(
        clusters[[subcat_col, "Cluster_Label", "Total_Sales_Volume", "YoY_Growth_Rate_%",
                  "Sales_Volatility", "Avg_Order_Value"]]
        .sort_values("Cluster_Label")
        .round(2),
        use_container_width=True,
    )

    st.subheader("Recommended Stocking Strategy")
    strategy_map = {
        "High Volume, Stable Demand": "Maintain steady safety stock with automated reorder points.",
        "Low Volume, High Volatility": "Keep lean base inventory; use smaller, more frequent orders.",
        "Growing Demand": "Increase safety stock ahead of trend; review reorder points monthly.",
        "Declining Demand": "Trim inventory commitments; consider markdowns to clear stock.",
    }
    for label in clusters["Cluster_Label"].unique():
        st.markdown(f"**{label}**: {strategy_map.get(label, 'Review manually.')}")
