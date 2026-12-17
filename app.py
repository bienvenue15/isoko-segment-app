"""Isoko Supermarket customer segment finder.

Deployment of the K-Means model trained in the Practical CAT (Unsupervised Learning, Question 1).
The app loads the saved scaler and model and classifies new customers. It never retrains.
"""
import joblib
import pandas as pd
import streamlit as st

FEATURES = ["Age", "MonthlyIncome_RWF", "VisitsPerMonth", "AvgBasket_RWF",
            "MoMoPayment_Percent", "Distance_km", "Membership_Months"]

LABELS = {
    "Age": "Age (years)",
    "MonthlyIncome_RWF": "Monthly income (RWF)",
    "VisitsPerMonth": "Visits per month",
    "AvgBasket_RWF": "Average basket (RWF)",
    "MoMoPayment_Percent": "MoMo payments (%)",
    "Distance_km": "Distance to shop (km)",
    "Membership_Months": "Membership (months)",
}

# Cluster number -> (segment name, customers in training data, who they are, recommended action)
SEGMENTS = {
    0: ("Premium bulk shopper", 63,
        "High income, few visits, very large baskets, live far from the shop.",
        "Home delivery or phone ordering with bulk and premium offers."),
    1: ("Middle-income family shopper", 87,
        "Middle income, medium baskets, close to the average customer on most things.",
        "Discounted family bundles to grow each basket."),
    2: ("Loyal neighbourhood shopper", 60,
        "Older, live very near, visit most often, small baskets, long members, pay mostly cash.",
        "Loyalty points on daily items, usable with cash."),
    3: ("Young digital newcomer", 90,
        "Youngest, lowest income, new members, small baskets, pay mostly by Mobile Money.",
        "Small MoMo cashback and SMS offers on low-price items."),
}

EXAMPLES = {
    "Young MoMo user": [24, 110000, 4, 4500, 85, 1.8, 6],
    "Older daily visitor": [52, 230000, 17, 6000, 20, 0.8, 55],
    "High earner living far": [44, 950000, 5, 55000, 70, 7.0, 34],
    "Average family shopper": [37, 380000, 6, 19000, 55, 3.5, 28],
}


@st.cache_resource
def load_model():
    """Loads the two files saved from the notebook. Runs once, then stays in memory."""
    return joblib.load("isoko_scaler.joblib"), joblib.load("isoko_kmeans.joblib")


def classify(scaler, kmeans, table):
    """Takes a table with the 7 features and returns the cluster of each row and its distance to every centre."""
    scaled = scaler.transform(table[FEATURES])       # same scaling as in training
    clusters = kmeans.predict(scaled)                # nearest cluster centre
    distances = kmeans.transform(scaled)             # distance to each of the 4 centres
    return clusters, distances


def centres_in_real_units(scaler, kmeans):
    """Converts the cluster centres from scaled units back to years, francs, km and so on."""
    real = scaler.inverse_transform(kmeans.cluster_centers_)
    table = pd.DataFrame(real, columns=[LABELS[f] for f in FEATURES]).round(1)
    table.insert(0, "Segment", [SEGMENTS[i][0] for i in range(len(table))])
    return table


# ---------------------------------------------------------------- pages
def page_home():
    st.title("Isoko Supermarket: customer segments")
    st.write(
        "Isoko Supermarket used to send the same promotion to every customer, and few customers responded. "
        "This app uses a machine learning model to place a customer in one of **four segments**, "
        "so that each customer receives a promotion that fits them."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers used for training", "300")
    c2.metric("Segments found", "4")
    c3.metric("Silhouette score", "0.54")

    st.subheader("How to use this app")
    st.markdown(
        "1. Open **Find segment** in the menu on the left.\n"
        "2. Enter the details of one customer, or upload a file with many customers.\n"
        "3. The app returns the segment and the promotion recommended for it.\n\n"
        "The page **The four segments** describes each group, and **About the model** explains how the model was built."
    )
    st.subheader("The four segments at a glance")
    st.dataframe(
        pd.DataFrame([{"Segment": s[0], "Customers": s[1], "Recommended action": s[3]} for s in SEGMENTS.values()]),
        hide_index=True, width="stretch",
    )
    st.info("The model was trained on simulated data for a practical assessment. It does not describe real people.")


def page_predict(scaler, kmeans):
    st.title("Find a customer's segment")
    one, many = st.tabs(["One customer", "Many customers (file)"])

    with one:
        choice = st.selectbox("Start from an example customer (optional)", ["Enter my own values"] + list(EXAMPLES))
        start = EXAMPLES.get(choice, [30, 300000, 5, 10000, 50, 2.0, 12])
        left, right = st.columns(2)
        with left:
            age = st.number_input(LABELS["Age"], 18, 100, start[0])
            income = st.number_input(LABELS["MonthlyIncome_RWF"], 0, 5000000, start[1], step=10000)
            visits = st.number_input(LABELS["VisitsPerMonth"], 0, 31, start[2])
            basket = st.number_input(LABELS["AvgBasket_RWF"], 0, 500000, start[3], step=500)
        with right:
            momo = st.number_input(LABELS["MoMoPayment_Percent"], 0, 100, start[4])
            distance = st.number_input(LABELS["Distance_km"], 0.0, 50.0, float(start[5]), step=0.1)
            months = st.number_input(LABELS["Membership_Months"], 0, 240, start[6])

        if st.button("Find segment", type="primary"):
            row = pd.DataFrame([[age, income, visits, basket, momo, distance, months]], columns=FEATURES)
            clusters, distances = classify(scaler, kmeans, row)
            cluster = int(clusters[0])
            name, _, who, action = SEGMENTS[cluster]
            st.success(f"Segment: {name} (cluster {cluster})")
            st.write(f"**Who they are:** {who}")
            st.write(f"**Recommended action:** {action}")
            st.write("**How close the customer is to each segment** (smaller distance = more similar):")
            st.dataframe(
                pd.DataFrame({"Segment": [SEGMENTS[i][0] for i in range(4)],
                              "Distance to centre": distances[0].round(2)}),
                hide_index=True, width="stretch",
            )

    with many:
        st.write("Upload a CSV file with one customer per row. It must contain these seven columns:")
        st.code(", ".join(FEATURES))
        sample = pd.DataFrame(list(EXAMPLES.values()), columns=FEATURES)
        st.download_button("Download a sample file", sample.to_csv(index=False), "sample_customers.csv", "text/csv")

        uploaded = st.file_uploader("Customer file (CSV)", type="csv")
        if uploaded is not None:
            try:
                data = pd.read_csv(uploaded)
            except Exception:
                st.error("The file could not be read. Please upload a CSV file.")
                return
            missing_cols = [c for c in FEATURES if c not in data.columns]
            if missing_cols:
                st.error("These columns are missing from the file: " + ", ".join(missing_cols))
                return
            numbers = data[FEATURES].apply(pd.to_numeric, errors="coerce")
            complete = numbers.notna().all(axis=1)
            result = data.copy()
            result["Segment"] = "Not classified (missing or invalid value)"
            result["RecommendedAction"] = ""
            if complete.any():
                clusters, _ = classify(scaler, kmeans, numbers[complete])
                result.loc[complete, "Segment"] = [SEGMENTS[int(c)][0] for c in clusters]
                result.loc[complete, "RecommendedAction"] = [SEGMENTS[int(c)][3] for c in clusters]
            st.success(f"{int(complete.sum())} of {len(data)} customers classified.")
            if (~complete).any():
                st.warning(f"{int((~complete).sum())} rows have a missing or invalid value and were not classified.")
            st.write("**Customers per segment**")
            st.bar_chart(result.loc[complete, "Segment"].value_counts())
            st.dataframe(result, hide_index=True, width="stretch")
            st.download_button("Download the results", result.to_csv(index=False), "customers_with_segments.csv", "text/csv")


def page_segments(scaler, kmeans):
    st.title("The four segments")
    st.write("Each segment is a group of customers who are similar to each other. "
             "The numbers below are the centre of each group: its average customer.")
    st.dataframe(centres_in_real_units(scaler, kmeans), hide_index=True, width="stretch")
    st.caption("These values are read directly from the deployed model, converted back to real units.")

    for number, (name, size, who, action) in SEGMENTS.items():
        with st.expander(f"{name}  |  cluster {number}  |  {size} customers in training"):
            st.write(f"**Who they are:** {who}")
            st.write(f"**Recommended action:** {action}")

    st.subheader("How well the segments are separated")
    st.image("assets/q1_pca_clusters.png",
             caption="Each point is one training customer, placed with PCA (two components keep 87.9% of the information).")
    st.image("assets/q1_cluster_profile.png",
             caption="Red = above the average customer, blue = below.")


def page_about(scaler, kmeans):
    st.title("About the model")
    st.subheader("How it was built")
    st.markdown(
        "1. **Data:** 305 customer records with 7 numeric features.\n"
        "2. **Cleaning:** 5 duplicate rows removed (300 customers left); 19 missing values filled with the median.\n"
        "3. **Scaling:** `StandardScaler`, so that income (hundreds of thousands) does not overpower visits (up to 20).\n"
        "4. **Number of clusters:** the elbow method and the silhouette score, which led to 4.\n"
        "5. **Model:** K-Means with 4 clusters.\n"
        "6. **Check:** hierarchical clustering gave the same groups (Adjusted Rand Index = 1.0)."
    )
    st.subheader("How this app uses it")
    st.markdown(
        "- The notebook saved two files: the scaler (`isoko_scaler.joblib`) and the model (`isoko_kmeans.joblib`).\n"
        "- The app loads them once when it starts. It does **not** train anything.\n"
        "- For each customer it applies the saved scaling, then finds the nearest of the 4 saved cluster centres."
    )
    st.subheader("What the deployed model contains")
    c1, c2 = st.columns(2)
    c1.metric("Clusters", int(kmeans.n_clusters))
    c2.metric("Features", int(kmeans.cluster_centers_.shape[1]))
    st.write("Average and spread of each feature, as learned by the scaler:")
    st.dataframe(
        pd.DataFrame({"Feature": [LABELS[f] for f in FEATURES],
                      "Mean": scaler.mean_.round(1), "Standard deviation": scaler.scale_.round(1)}),
        hide_index=True, width="stretch",
    )
    st.subheader("Limits")
    st.markdown(
        "- The training data is simulated, so real customers would be less neatly separated.\n"
        "- The model gives every customer a segment, even an unusual one. A large distance to every centre is a sign "
        "that the customer does not fit any segment well.\n"
        "- Customer habits change, so the model should be retrained on fresh data every few months, "
        "and the segment names checked again after each retraining."
    )
    st.caption("Practical CAT, Unsupervised Learning. IGIHOZO Bienvenue (26RP00279), RP Kigali College.")


# ---------------------------------------------------------------- navigation
st.set_page_config(page_title="Isoko customer segments", page_icon="🛒", layout="centered")
scaler, kmeans = load_model()

st.sidebar.title("Isoko segments")
page = st.sidebar.radio("Menu", ["Home", "Find segment", "The four segments", "About the model"])
st.sidebar.caption("K-Means model, 4 segments.\nTrained on simulated data.")

if page == "Home":
    page_home()
elif page == "Find segment":
    page_predict(scaler, kmeans)
elif page == "The four segments":
    page_segments(scaler, kmeans)
else:
    page_about(scaler, kmeans)
