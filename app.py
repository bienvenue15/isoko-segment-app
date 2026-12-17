"""Isoko Supermarket customer segment finder.

Loads the scaler and the K-Means model saved in the Question 1 notebook
and returns the segment of a new customer.
"""
import joblib
import pandas as pd
import streamlit as st

FEATURES = ["Age", "MonthlyIncome_RWF", "VisitsPerMonth", "AvgBasket_RWF",
            "MoMoPayment_Percent", "Distance_km", "Membership_Months"]

SEGMENTS = {
    0: ("Premium bulk shopper", "Home delivery or phone ordering with bulk offers."),
    1: ("Middle-income family shopper", "Discounted family bundles to grow each basket."),
    2: ("Loyal neighbourhood shopper", "Loyalty points on daily items, usable with cash."),
    3: ("Young digital newcomer", "Small MoMo cashback and SMS offers on low-price items."),
}

EXAMPLES = {
    "Young MoMo user": [24, 110000, 4, 4500, 85, 1.8, 6],
    "Older daily visitor": [52, 230000, 17, 6000, 20, 0.8, 55],
    "High earner living far": [44, 950000, 5, 55000, 70, 7.0, 34],
    "Average family shopper": [37, 380000, 6, 19000, 55, 3.5, 28],
}


@st.cache_resource
def load_model():
    return joblib.load("isoko_scaler.joblib"), joblib.load("isoko_kmeans.joblib")


def predict(scaler, kmeans, values):
    row = pd.DataFrame([values], columns=FEATURES)
    scaled = scaler.transform(row)                      # same scaling as in training
    cluster = int(kmeans.predict(scaled)[0])            # nearest cluster centre
    distances = kmeans.transform(scaled)[0]             # distance to each of the 4 centres
    return cluster, distances


st.set_page_config(page_title="Isoko customer segments", page_icon="🛒")
st.title("Isoko Supermarket: customer segment finder")
st.write("Enter the details of a customer. The trained K-Means model returns the "
         "segment the customer belongs to and the promotion recommended for that segment.")
st.caption("Practical CAT, Unsupervised Learning. IGIHOZO Bienvenue (26RP00279). "
           "The model was trained on simulated data.")

scaler, kmeans = load_model()

choice = st.selectbox("Start from an example customer (optional)", ["Enter my own values"] + list(EXAMPLES))
start = EXAMPLES.get(choice, [30, 300000, 5, 10000, 50, 2.0, 12])

left, right = st.columns(2)
with left:
    age = st.number_input("Age (years)", 18, 100, start[0])
    income = st.number_input("Monthly income (RWF)", 0, 5000000, start[1], step=10000)
    visits = st.number_input("Visits per month", 0, 31, start[2])
    basket = st.number_input("Average basket per visit (RWF)", 0, 500000, start[3], step=500)
with right:
    momo = st.number_input("Payments by Mobile Money (%)", 0, 100, start[4])
    distance = st.number_input("Distance from home to shop (km)", 0.0, 50.0, float(start[5]), step=0.1)
    months = st.number_input("Membership (months)", 0, 240, start[6])

if st.button("Find segment", type="primary"):
    cluster, distances = predict(scaler, kmeans, [age, income, visits, basket, momo, distance, months])
    name, action = SEGMENTS[cluster]
    st.success(f"Segment: {name} (cluster {cluster})")
    st.write(f"**Recommended action:** {action}")
    st.write("**How close the customer is to each segment** (smaller distance = more similar):")
    table = pd.DataFrame({"Segment": [SEGMENTS[i][0] for i in range(4)],
                          "Distance to centre": distances.round(2)})
    st.dataframe(table, hide_index=True, width="stretch")
