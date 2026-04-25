import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Airbnb NYC Investor Tool",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM STYLE
# ============================================================
st.markdown("""
<style>
    .main {
        background-color: #ffffff;
    }
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }
    h1, h2, h3 {
        color: #12355B;
        font-weight: 700;
    }
    .section-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #12355B;
        margin-top: 1rem;
        margin-bottom: 0.6rem;
        border-left: 6px solid #2A9D8F;
        padding-left: 12px;
    }
    .insight-card {
        background: #F8FBFF;
        border: 1px solid #DCE6F2;
        border-left: 6px solid #2A9D8F;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .warn-card {
        background: #FFF8F2;
        border: 1px solid #F1D4B8;
        border-left: 6px solid #F4A261;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .summary-box {
        background-color: #F7F9FC;
        padding: 1rem;
        border-radius: 12px;
        border: 1px solid #E4EAF2;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD DATA
# ============================================================
@st.cache_data
def load_data():
    return pd.read_csv("cleaned_airbnb_data.csv")

@st.cache_resource
def load_model():
    model = joblib.load("best_airbnb_model_compressed.pkl")
    features = joblib.load("model_features.pkl")
    return model, features

data = load_data()
model, feature_columns = load_model()

# ============================================================
# BASIC SAFETY CHECK
# ============================================================
required_cols = [
    "neighbourhood_group",
    "room_type",
    "latitude",
    "longitude",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
    "price"
]

missing_required = [c for c in required_cols if c not in data.columns]
if missing_required:
    st.error(f"Missing columns in cleaned_airbnb_data.csv: {missing_required}")
    st.stop()

has_neighbourhood = "neighbourhood" in data.columns

# ============================================================
# HEADER
# ============================================================
st.title("Airbnb NYC Investor & Host Decision Tool")
st.markdown(
    "Estimate a fair listing price, benchmark market position, evaluate revenue potential, "
    "and generate decision-oriented insights for hosts and real estate investors."
)

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.header("Listing Configuration")

# ----- Location -----
st.sidebar.subheader("Location")

boroughs = sorted(data["neighbourhood_group"].dropna().unique())

neighbourhood_group = st.sidebar.selectbox(
    "Neighbourhood Group",
    boroughs,
    help="Select the NYC borough where the listing is located.",
    key="sb_neighbourhood_group"
)

if has_neighbourhood:
    neighbourhood_options = sorted(
        data.loc[data["neighbourhood_group"] == neighbourhood_group, "neighbourhood"]
        .dropna().unique()
    )
    neighbourhood = st.sidebar.selectbox(
        "Neighbourhood",
        neighbourhood_options,
        help="Choose a more specific local area.",
        key="sb_neighbourhood"
    )
else:
    neighbourhood = None

room_type = st.sidebar.selectbox(
    "Room Type",
    sorted(data["room_type"].dropna().unique()),
    help="Room type strongly influences expected price.",
    key="sb_room_type"
)

borough_avg = data[data["neighbourhood_group"] == neighbourhood_group]["price"].mean()
room_avg = data[data["room_type"] == room_type]["price"].mean()

st.sidebar.caption(f"Average price in {neighbourhood_group}: ${borough_avg:.2f}")
st.sidebar.caption(f"Average price for {room_type}: ${room_avg:.2f}")

if room_type == "Entire home/apt":
    st.sidebar.info("Usually the highest-priced segment.")
elif room_type == "Private room":
    st.sidebar.info("Usually priced below full apartments.")
else:
    st.sidebar.info("Usually the lowest-priced segment.")

latitude = st.sidebar.slider(
    "Latitude",
    float(data["latitude"].min()),
    float(data["latitude"].max()),
    float(data["latitude"].median()),
    key="sb_latitude"
)

longitude = st.sidebar.slider(
    "Longitude",
    float(data["longitude"].min()),
    float(data["longitude"].max()),
    float(data["longitude"].median()),
    key="sb_longitude"
)

# ----- Listing characteristics -----
st.sidebar.subheader("Listing Characteristics")

minimum_nights = st.sidebar.slider(
    "Minimum Nights",
    1, 30, 3,
    help="Higher minimum stay requirements may affect demand and pricing.",
    key="sb_minimum_nights"
)

availability_365 = st.sidebar.slider(
    "Availability per Year",
    0, 365, 180,
    help="High availability may reduce scarcity.",
    key="sb_availability_365"
)

calculated_host_listings_count = st.sidebar.slider(
    "Host Listings Count",
    1, 50, 1,
    help="Higher values may indicate a more professional host.",
    key="sb_host_listings_count"
)

# ----- Demand indicators -----
st.sidebar.subheader("Demand Indicators")

number_of_reviews = st.sidebar.slider(
    "Number of Reviews",
    0, 300, 10,
    help="Reviews often reflect trust and booking activity.",
    key="sb_number_of_reviews"
)

reviews_per_month = st.sidebar.slider(
    "Reviews per Month",
    0.0, 10.0, 1.0, 0.1,
    help="Higher monthly review activity may indicate stronger demand.",
    key="sb_reviews_per_month"
)

# ----- Pricing input -----
st.sidebar.subheader("Pricing Input")

actual_price = st.sidebar.number_input(
    "Current / Asking Price",
    min_value=10.0,
    value=100.0,
    step=5.0,
    help="Enter the listing price you want to compare against the model estimate.",
    key="sb_actual_price"
)

# ============================================================
# BUILD INPUT
# ============================================================
input_dict = {
    "minimum_nights": minimum_nights,
    "number_of_reviews": number_of_reviews,
    "reviews_per_month": reviews_per_month,
    "calculated_host_listings_count": calculated_host_listings_count,
    "availability_365": availability_365,
    "latitude": latitude,
    "longitude": longitude
}

for col in feature_columns:
    if col.startswith("neighbourhood_group_"):
        input_dict[col] = 1 if col == f"neighbourhood_group_{neighbourhood_group}" else 0
    elif col.startswith("room_type_"):
        input_dict[col] = 1 if col == f"room_type_{room_type}" else 0
    elif has_neighbourhood and col.startswith("neighbourhood_"):
        input_dict[col] = 1 if neighbourhood is not None and col == f"neighbourhood_{neighbourhood}" else 0

for col in feature_columns:
    if col not in input_dict:
        input_dict[col] = 0

input_df = pd.DataFrame([input_dict])[feature_columns]

predicted_price = float(model.predict(input_df)[0])
estimated_yearly_revenue = predicted_price * availability_365
estimated_monthly_revenue = estimated_yearly_revenue / 12

# ============================================================
# MARKET COMPARISON
# ============================================================
similar = data[
    (data["neighbourhood_group"] == neighbourhood_group) &
    (data["room_type"] == room_type)
].copy()

if has_neighbourhood and neighbourhood is not None:
    neighbourhood_subset = similar[similar["neighbourhood"] == neighbourhood].copy()
    if len(neighbourhood_subset) >= 10:
        similar = neighbourhood_subset

area_avg = similar["price"].mean() if len(similar) > 0 else data["price"].mean()
area_median = similar["price"].median() if len(similar) > 0 else data["price"].median()
area_std = similar["price"].std() if len(similar) > 1 else data["price"].std()

# ============================================================
# PRICE BENCHMARK
# ============================================================
diff_pct = (actual_price - predicted_price) / predicted_price if predicted_price != 0 else 0

if diff_pct < -0.10:
    price_label = "Underpriced"
elif diff_pct > 0.10:
    price_label = "Overpriced"
else:
    price_label = "Fairly Priced"

if predicted_price < area_median * 0.9:
    market_position = "Budget"
elif predicted_price > area_avg * 1.1:
    market_position = "Premium"
else:
    market_position = "Average"

# ============================================================
# RISK + DECISION METRICS
# ============================================================
risk_score = 0
if number_of_reviews < 5:
    risk_score += 1
if reviews_per_month < 0.5:
    risk_score += 1
if abs(diff_pct) > 0.20:
    risk_score += 1
if availability_365 > 300:
    risk_score += 1

if risk_score <= 1:
    risk_level = "Low"
elif risk_score == 2:
    risk_level = "Medium"
else:
    risk_level = "High"

if reviews_per_month >= 2.0:
    demand_level = "High Demand"
elif reviews_per_month >= 0.8:
    demand_level = "Moderate Demand"
else:
    demand_level = "Low Demand"

investment_score = 50
if price_label == "Underpriced":
    investment_score += 18
elif price_label == "Fairly Priced":
    investment_score += 8

if reviews_per_month >= 1.5:
    investment_score += 10
elif reviews_per_month < 0.4:
    investment_score -= 8

if number_of_reviews >= 30:
    investment_score += 8
elif number_of_reviews < 5:
    investment_score -= 6

if market_position == "Premium":
    investment_score += 6
elif market_position == "Budget":
    investment_score -= 2

if availability_365 > 250:
    investment_score -= 5

investment_score = max(0, min(100, investment_score))

error_margin = max(18, area_std * 0.35 if pd.notnull(area_std) else 18)
lower_bound = max(0, predicted_price - error_margin)
upper_bound = predicted_price + error_margin

price_percentile = (
    (similar["price"] < predicted_price).mean() * 100
    if len(similar) > 0 else
    (data["price"] < predicted_price).mean() * 100
)

# ============================================================
# DASHBOARD METRICS
# ============================================================
st.markdown('<div class="section-title">Decision Dashboard</div>', unsafe_allow_html=True)

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Predicted Price", f"${predicted_price:,.2f}", f"${lower_bound:,.0f} to ${upper_bound:,.0f}")
m2.metric("Price Position", price_label)
m3.metric("Yearly Revenue", f"${estimated_yearly_revenue:,.0f}", f"${estimated_monthly_revenue:,.0f}/month")
m4.metric("Risk Level", risk_level)
m5.metric("Investment Score", f"{investment_score}/100")
m6.metric("Market Position", market_position)

st.caption(
    f"Comparable listings used: {len(similar)} | "
    f"Predicted price percentile in selected market: {price_percentile:.1f}%"
)

# ============================================================
# SMART INSIGHTS
# ============================================================
st.markdown('<div class="section-title">Smart Insights</div>', unsafe_allow_html=True)

insights = []
warnings = []
recommendations = []

if price_label == "Underpriced":
    insights.append(
        "This listing appears underpriced relative to the model estimate. "
        "It may support stronger occupancy, but some revenue may be left on the table."
    )
elif price_label == "Overpriced":
    insights.append(
        "This listing appears overpriced relative to the expected market value. "
        "That may reduce competitiveness and booking potential."
    )
else:
    insights.append(
        "The asking price is close to the estimated fair value, which suggests balanced positioning."
    )

if neighbourhood_group == "Manhattan":
    insights.append("Manhattan generally supports stronger pricing power than most other boroughs.")
elif neighbourhood_group == "Brooklyn":
    insights.append("Brooklyn remains one of the strongest boroughs for listing activity and pricing.")

if room_type == "Entire home/apt":
    insights.append("Entire homes usually capture premium pricing because they offer full privacy.")
elif room_type == "Private room":
    insights.append("Private rooms usually compete more on affordability than full apartments.")
else:
    insights.append("Shared rooms belong to the lowest-price segment and depend on value positioning.")

if reviews_per_month >= 2.0:
    insights.append("The selected review activity level is consistent with strong demand.")
elif reviews_per_month < 0.5:
    warnings.append("Low review activity may indicate weaker demand or limited recent booking momentum.")

if availability_365 > 250:
    warnings.append("High availability may reduce scarcity and weaken pricing power.")
elif availability_365 < 60:
    insights.append("Low availability may support scarcity and better price discipline.")

if calculated_host_listings_count >= 5:
    insights.append("This host profile suggests a more professional or multi-listing strategy.")
else:
    insights.append("This host profile looks closer to an individual or small-scale operator.")

if price_label == "Overpriced":
    recommendations.append("Consider reducing the asking price or improving listing quality to remain competitive.")
if price_label == "Underpriced":
    recommendations.append("There may be room to increase the asking price while remaining market-aligned.")
if risk_level == "High":
    recommendations.append("Monitor demand indicators carefully before making an aggressive pricing or investment decision.")
if market_position == "Premium":
    recommendations.append("A premium strategy should be supported by strong listing quality, visuals, and guest trust.")
if demand_level == "Low Demand":
    recommendations.append("Improving visibility and review activity may be more important than increasing price.")

left_col, right_col = st.columns([1.5, 1])

with left_col:
    for item in insights:
        st.markdown(f'<div class="insight-card">{item}</div>', unsafe_allow_html=True)
    for item in warnings:
        st.markdown(f'<div class="warn-card">{item}</div>', unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="summary-box">', unsafe_allow_html=True)
    st.markdown("**Decision Summary**")
    st.write(f"- Demand outlook: **{demand_level}**")
    st.write(f"- Local average comparable price: **${area_avg:,.2f}**")
    st.write(f"- Local median comparable price: **${area_median:,.2f}**")
    st.write(f"- Pricing gap vs asking price: **{diff_pct*100:+.1f}%**")
    st.write(f"- Selected market category: **{market_position}**")
    st.markdown("**Recommended Action**")
    if recommendations:
        for rec in recommendations:
            st.write(f"- {rec}")
    else:
        st.write("- Current configuration looks reasonably aligned with the local market.")
    st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# INTERACTIVE CHARTS
# ============================================================
st.markdown('<div class="section-title">Interactive Market Analysis</div>', unsafe_allow_html=True)

primary = "#12355B"
accent = "#2A9D8F"
warning = "#F4A261"
soft = "#6C8EBF"

c1, c2 = st.columns(2)

with c1:
    fig1 = px.scatter(
        data,
        x="availability_365",
        y="price",
        color="room_type",
        title="Price vs Availability",
        color_discrete_sequence=[primary, accent, warning]
    )
    fig1.add_scatter(
        x=[availability_365],
        y=[predicted_price],
        mode="markers",
        marker=dict(size=14, color="red", symbol="diamond"),
        name="Selected Listing"
    )
    fig1.update_layout(title_font_color=primary)
    st.plotly_chart(fig1, use_container_width=True)

with c2:
    fig2 = px.scatter(
        data,
        x="number_of_reviews",
        y="price",
        color="neighbourhood_group",
        title="Price vs Number of Reviews"
    )
    fig2.add_scatter(
        x=[number_of_reviews],
        y=[predicted_price],
        mode="markers",
        marker=dict(size=14, color="red", symbol="diamond"),
        name="Selected Listing"
    )
    fig2.update_layout(title_font_color=primary)
    st.plotly_chart(fig2, use_container_width=True)

c3, c4 = st.columns(2)

with c3:
    subset = data[data["neighbourhood_group"] == neighbourhood_group].copy()
    if has_neighbourhood and neighbourhood is not None:
        narrow = subset[subset["neighbourhood"] == neighbourhood].copy()
        if len(narrow) >= 10:
            subset = narrow

    fig3 = px.histogram(
        subset,
        x="price",
        nbins=30,
        title="Price Distribution in Selected Market",
        color_discrete_sequence=[accent]
    )
    fig3.add_vline(x=predicted_price, line_dash="dash", line_color="red")
    fig3.update_layout(title_font_color=primary)
    st.plotly_chart(fig3, use_container_width=True)

with c4:
    comparison_df = pd.DataFrame({
        "Category": ["Predicted Price", "Asking Price", "Local Average", "Local Median"],
        "Value": [predicted_price, actual_price, area_avg, area_median]
    })
    fig4 = px.bar(
        comparison_df,
        x="Category",
        y="Value",
        title="Pricing Comparison",
        color="Category",
        color_discrete_sequence=[primary, warning, accent, soft]
    )
    fig4.update_layout(showlegend=False, title_font_color=primary)
    st.plotly_chart(fig4, use_container_width=True)

c5, c6 = st.columns(2)

with c5:
    revenue_df = pd.DataFrame({
        "Metric": ["Monthly Revenue", "Yearly Revenue"],
        "Value": [estimated_monthly_revenue, estimated_yearly_revenue]
    })
    fig5 = px.bar(
        revenue_df,
        x="Metric",
        y="Value",
        title="Revenue Potential",
        color="Metric",
        color_discrete_sequence=[accent, primary]
    )
    fig5.update_layout(showlegend=False, title_font_color=primary)
    st.plotly_chart(fig5, use_container_width=True)

with c6:
    indicator_df = pd.DataFrame({
        "Metric": ["Investment Score", "Demand Strength", "Risk Buffer"],
        "Value": [
            investment_score,
            min(100, reviews_per_month * 25 + min(number_of_reviews, 100) * 0.3),
            max(0, 100 - risk_score * 25)
        ]
    })
    fig6 = px.bar(
        indicator_df,
        x="Metric",
        y="Value",
        title="Decision Support Indicators",
        color="Metric",
        color_discrete_sequence=[primary, accent, warning]
    )
    fig6.update_layout(showlegend=False, title_font_color=primary, yaxis_range=[0, 100])
    st.plotly_chart(fig6, use_container_width=True)

# ============================================================
# SIMILAR LISTINGS
# ============================================================
st.markdown('<div class="section-title">Comparable Listings Snapshot</div>', unsafe_allow_html=True)

if len(similar) > 0:
    cols = ["neighbourhood_group", "room_type", "price", "availability_365", "number_of_reviews", "reviews_per_month"]
    if has_neighbourhood:
        cols.insert(1, "neighbourhood")
    st.dataframe(
        similar[cols].sort_values("price").head(15),
        use_container_width=True
    )
else:
    st.info("No comparable listings were found for the selected configuration.")

st.markdown("---")
st.caption(
    "Built as a decision-support prototype for Airbnb hosts and real estate investors. "
    "Use model outputs as analytical guidance, not as a guaranteed pricing rule."
)
