import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

st.set_page_config(page_title="Airbnb Investor Tool", layout="wide")

# -----------------------------
# LOAD FILES
# -----------------------------
model = joblib.load("best_airbnb_model_compressed.pkl")
feature_columns = joblib.load("model_features.pkl")
data = pd.read_csv("cleaned_airbnb_data.csv")

st.title("Airbnb NYC Investor Decision Tool")
st.markdown("Estimate listing price, benchmark pricing, and evaluate revenue potential.")

# -----------------------------
# SIDEBAR INPUTS
# -----------------------------
# -----------------------------
# SIDEBAR INPUTS
# -----------------------------
st.sidebar.header("Listing Configuration")

# ===== Location =====
st.sidebar.subheader("Location")

neighbourhood_group = st.sidebar.selectbox(
    "Neighbourhood Group",
    sorted(data["neighbourhood_group"].dropna().unique()),
    help="Select the NYC borough where the property is located."
)

room_type = st.sidebar.selectbox(
    "Room Type of the Listing",
    sorted(data["room_type"].dropna().unique()),
    help="Room type is one of the strongest drivers of Airbnb price."
)

borough_avg = data[data["neighbourhood_group"] == neighbourhood_group]["price"].mean()
room_type_avg = data[data["room_type"] == room_type]["price"].mean()

st.sidebar.caption(f"Average price in {neighbourhood_group}: ${borough_avg:.2f}")
st.sidebar.caption(f"Average price for {room_type}: ${room_type_avg:.2f}")

if room_type == "Entire home/apt":
    st.sidebar.info("Usually the highest-priced option.")
elif room_type == "Private room":
    st.sidebar.info("Usually priced below full apartments.")
else:
    st.sidebar.info("Usually the lowest-priced option.")

latitude = st.sidebar.slider(
    "Latitude",
    float(data["latitude"].min()),
    float(data["latitude"].max()),
    float(data["latitude"].median())
)

longitude = st.sidebar.slider(
    "Longitude",
    float(data["longitude"].min()),
    float(data["longitude"].max()),
    float(data["longitude"].median())
)

# ===== Listing characteristics =====
st.sidebar.subheader("Listing Characteristics")

minimum_nights = st.sidebar.slider(
    "Minimum Nights",
    1, 30, 3,
    help="Higher minimum stay requirements may affect pricing and demand."
)

availability_365 = st.sidebar.slider(
    "Availability per Year",
    0, 365, 180,
    help="Higher availability can indicate lower scarcity."
)

calculated_host_listings_count = st.sidebar.slider(
    "Host Listings Count",
    1, 50, 1,
    help="A high number may indicate a more professional host."
)

# ===== Demand indicators =====
st.sidebar.subheader("Demand Indicators")

number_of_reviews = st.sidebar.slider(
    "Number of Reviews",
    0, 300, 10,
    help="Reviews often reflect trust and booking activity."
)

reviews_per_month = st.sidebar.slider(
    "Reviews per Month",
    0.0, 10.0, 1.0, 0.1,
    help="Higher monthly review activity may indicate stronger demand."
)

# ===== Pricing input =====
st.sidebar.subheader("Pricing Input")

actual_price = st.sidebar.number_input(
    "Actual / Asking Price",
    min_value=10.0,
    value=100.0,
    step=5.0,
    help="Enter the price you want to compare with the predicted fair value."
)

# ===== Quick market summary =====
st.sidebar.subheader("Quick Market Summary")

local_subset = data[
    (data["neighbourhood_group"] == neighbourhood_group) &
    (data["room_type"] == room_type)
]

if len(local_subset) > 0:
    local_avg = local_subset["price"].mean()
    local_median = local_subset["price"].median()
    st.sidebar.caption(f"Local average: ${local_avg:.2f}")
    st.sidebar.caption(f"Local median: ${local_median:.2f}")
    st.sidebar.caption(f"Comparable listings: {len(local_subset)}")
else:
    st.sidebar.caption("No exact comparable listings found.")

neighbourhood_group = st.sidebar.selectbox(
    "Neighbourhood Group",
    sorted(data["neighbourhood_group"].dropna().unique())
)

room_type = st.sidebar.selectbox(
    "Room Type",
    sorted(data["room_type"].dropna().unique())
)

minimum_nights = st.sidebar.slider("Minimum Nights", 1, 30, 3)
availability_365 = st.sidebar.slider("Availability 365", 0, 365, 180)
number_of_reviews = st.sidebar.slider("Number of Reviews", 0, 300, 10)
reviews_per_month = st.sidebar.slider("Reviews per Month", 0.0, 10.0, 1.0, 0.1)
calculated_host_listings_count = st.sidebar.slider("Host Listings Count", 1, 50, 1)
latitude = st.sidebar.slider("Latitude", float(data["latitude"].min()), float(data["latitude"].max()), float(data["latitude"].median()))
longitude = st.sidebar.slider("Longitude", float(data["longitude"].min()), float(data["longitude"].max()), float(data["longitude"].median()))
actual_price = st.sidebar.number_input("Actual / Asking Price", min_value=10.0, value=100.0, step=5.0)

# -----------------------------
# BUILD INPUT
# -----------------------------
input_dict = {
    "minimum_nights": minimum_nights,
    "number_of_reviews": number_of_reviews,
    "reviews_per_month": reviews_per_month,
    "calculated_host_listings_count": calculated_host_listings_count,
    "availability_365": availability_365,
    "latitude": latitude,
    "longitude": longitude,
}

# add dummy variables
for col in feature_columns:
    if col.startswith("neighbourhood_group_"):
        input_dict[col] = 1 if col == f"neighbourhood_group_{neighbourhood_group}" else 0
    elif col.startswith("room_type_"):
        input_dict[col] = 1 if col == f"room_type_{room_type}" else 0

# ensure all columns exist
for col in feature_columns:
    if col not in input_dict:
        input_dict[col] = 0

input_df = pd.DataFrame([input_dict])[feature_columns]

predicted_price = float(model.predict(input_df)[0])
estimated_revenue = predicted_price * availability_365

# -----------------------------
# PRICE BENCHMARK
# -----------------------------
diff_pct = (actual_price - predicted_price) / predicted_price

if diff_pct < -0.10:
    price_label = "Underpriced"
elif diff_pct > 0.10:
    price_label = "Overpriced"
else:
    price_label = "Fair"

# -----------------------------
# MARKET COMPARISON
# -----------------------------
similar = data[
    (data["neighbourhood_group"] == neighbourhood_group) &
    (data["room_type"] == room_type)
]

area_avg = similar["price"].mean() if len(similar) > 0 else data["price"].mean()
area_median = similar["price"].median() if len(similar) > 0 else data["price"].median()

if predicted_price < area_median:
    market_position = "Below Local Median"
elif predicted_price > area_avg:
    market_position = "Premium"
else:
    market_position = "Average"

# -----------------------------
# RISK LEVEL
# -----------------------------
risk_score = 0
if number_of_reviews < 5:
    risk_score += 1
if reviews_per_month < 0.5:
    risk_score += 1
if abs(diff_pct) > 0.20:
    risk_score += 1

if risk_score == 0:
    risk_level = "Low"
elif risk_score == 1:
    risk_level = "Medium"
else:
    risk_level = "High"

# -----------------------------
# TOP METRICS
# -----------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Predicted Price", f"${predicted_price:,.2f}")
col2.metric("Price Position", price_label)
col3.metric("Estimated Yearly Revenue", f"${estimated_revenue:,.0f}")
col4.metric("Risk Level", risk_level)

# -----------------------------
# INSIGHTS
# -----------------------------
st.subheader("Smart Insights")

insights = []

if price_label == "Underpriced":
    insights.append("This listing appears underpriced compared to the model estimate.")
elif price_label == "Overpriced":
    insights.append("This listing appears overpriced compared to the model estimate.")
else:
    insights.append("This listing is priced close to the model estimate.")

if availability_365 > 250:
    insights.append("High availability may reduce pricing power because the listing is less scarce.")

if room_type == "Private room":
    insights.append("Private rooms typically have lower prices than entire homes in the same market.")

if neighbourhood_group == "Manhattan":
    insights.append("Manhattan generally supports higher prices than other boroughs.")

if number_of_reviews > 50:
    insights.append("A high number of reviews may indicate stronger demand and trust.")

for ins in insights:
    st.write("- " + ins)

# -----------------------------
# CHARTS
# -----------------------------
st.subheader("Interactive Market Comparison")

chart1, chart2 = st.columns(2)

with chart1:
    fig1 = px.scatter(
        data,
        x="availability_365",
        y="price",
        color="room_type",
        title="Price vs Availability"
    )
    fig1.add_scatter(
        x=[availability_365],
        y=[predicted_price],
        mode="markers",
        marker=dict(size=14, color="red"),
        name="Your Listing"
    )
    st.plotly_chart(fig1, use_container_width=True)

with chart2:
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
        marker=dict(size=14, color="red"),
        name="Your Listing"
    )
    st.plotly_chart(fig2, use_container_width=True)

chart3, chart4 = st.columns(2)

with chart3:
    subset = data[data["neighbourhood_group"] == neighbourhood_group]
    fig3 = px.histogram(
        subset,
        x="price",
        nbins=30,
        title=f"Price Distribution in {neighbourhood_group}"
    )
    fig3.add_vline(x=predicted_price, line_dash="dash", line_color="red")
    st.plotly_chart(fig3, use_container_width=True)

with chart4:
    comparison_df = pd.DataFrame({
        "Category": ["Predicted Price", "Area Average", "Area Median"],
        "Value": [predicted_price, area_avg, area_median]
    })
    fig4 = px.bar(
        comparison_df,
        x="Category",
        y="Value",
        title="Comparison with Local Market"
    )
    st.plotly_chart(fig4, use_container_width=True)

# -----------------------------
# SIMILAR LISTINGS
# -----------------------------
st.subheader("Similar Listings Snapshot")
st.write(f"Number of similar listings found: {len(similar)}")

if len(similar) > 0:
    st.dataframe(similar[["neighbourhood_group", "room_type", "price", "availability_365", "number_of_reviews"]].head(10))
else:
    st.write("No similar listings found for this exact combination.")
