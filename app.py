"""Isoko Supermarket customer segment finder.

Deployment of the K-Means model trained in the Practical CAT (Unsupervised Learning, Question 1).
The app loads the saved scaler, model and PCA and classifies new customers. It never retrains.
"""
import altair as alt
import joblib
import numpy as np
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

# slider settings: (minimum, maximum, step, starting value)
SLIDERS = {
    "Age": (18, 80, 1, 30),
    "MonthlyIncome_RWF": (50000, 1500000, 10000, 300000),
    "VisitsPerMonth": (1, 25, 1, 5),
    "AvgBasket_RWF": (1000, 80000, 500, 10000),
    "MoMoPayment_Percent": (0, 100, 1, 50),
    "Distance_km": (0.1, 12.0, 0.1, 2.0),
    "Membership_Months": (0, 80, 1, 12),
}

# cluster number -> everything the app shows about that segment
SEGMENTS = {
    0: {"name": "Premium bulk shopper", "icon": "🛒", "colour": "#2E9E7B", "size": 63,
        "who": "High income, few visits, very large baskets, lives far from the shop.",
        "action": "Home delivery or phone ordering with bulk and premium offers.",
        "sms": "Isoko: Order by phone today and we deliver your bulk shopping to your door for free. Call 0788 000 000."},
    1: {"name": "Middle-income family shopper", "icon": "👨‍👩‍👧", "colour": "#E8743B", "size": 87,
        "who": "Middle income, medium baskets, close to the average customer on most things.",
        "action": "Discounted family bundles to grow each basket.",
        "sms": "Isoko: Family pack this month! Rice 10kg + oil 5L + sugar 5kg at 10% off. Valid until the 30th."},
    2: {"name": "Loyal neighbourhood shopper", "icon": "🏠", "colour": "#5B7DB8", "size": 60,
        "who": "Older, lives very near, visits most often, small baskets, long-time member, pays mostly cash.",
        "action": "Loyalty points on daily items, usable with cash.",
        "sms": "Isoko: Thank you for your loyalty! Double points on bread, milk and vegetables this week. Pay as you like."},
    3: {"name": "Young digital newcomer", "icon": "📱", "colour": "#D9539C", "size": 90,
        "who": "Youngest, lowest income, new member, small baskets, pays mostly by Mobile Money.",
        "action": "Small MoMo cashback and SMS offers on low-price items.",
        "sms": "Isoko: Pay with MoMo and get 5% cashback on any purchase above 3,000 RWF this weekend."},
}
NAMES = [SEGMENTS[i]["name"] for i in range(4)]
COLOURS = [SEGMENTS[i]["colour"] for i in range(4)]

EXAMPLES = {
    "📱 Young MoMo user": [24, 110000, 4, 4500, 85, 1.8, 6],
    "🏠 Older daily visitor": [52, 230000, 17, 6000, 20, 0.8, 55],
    "🛒 High earner living far": [44, 950000, 5, 55000, 70, 7.0, 34],
    "👨‍👩‍👧 Average family shopper": [37, 380000, 6, 19000, 55, 3.5, 28],
}

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 980px;}
.hero {background: linear-gradient(120deg, #0B6E4F 0%, #14936B 55%, #F2B544 130%); color: #fff;
       border-radius: 18px; padding: 1.6rem 1.8rem; margin-bottom: 1.1rem;}
.hero h1 {color: #fff; font-size: 2.0rem; margin: 0 0 .35rem 0; padding: 0;}
.hero p {color: #F4FBF7; font-size: 1.02rem; margin: 0;}
.card {border-radius: 16px; padding: 1.1rem 1.3rem; background: #fff; border: 1px solid #E4E0D2;
       border-left: 10px solid var(--c); margin-bottom: .8rem; box-shadow: 0 2px 10px rgba(0,0,0,.04);}
.card .tag {font-size: .78rem; letter-spacing: .08em; text-transform: uppercase; color: #6B756F;}
.card .name {font-size: 1.55rem; font-weight: 700; color: var(--c); line-height: 1.25;}
.card .line {margin-top: .35rem; color: #1F2A24;}
.mini {border-radius: 14px; padding: .9rem 1rem; background: #fff; border: 1px solid #E4E0D2;
       border-top: 6px solid var(--c); height: 100%;}
.mini .t {font-weight: 700; color: var(--c);}
.mini .s {font-size: .86rem; color: #4A554F; margin-top: .25rem;}
.bar-row {display: flex; align-items: center; gap: .6rem; margin: .32rem 0;}
.bar-label {width: 235px; font-size: .9rem;}
.bar-track {flex: 1; background: #ECE8DB; border-radius: 99px; height: 14px; overflow: hidden;}
.bar-fill {height: 14px; border-radius: 99px; background: var(--c);}
.bar-num {width: 44px; text-align: right; font-size: .9rem; font-variant-numeric: tabular-nums;}
.sms {background: #E9F6EF; border-radius: 16px 16px 16px 4px; padding: .8rem 1rem; max-width: 460px;
      border: 1px solid #CFE8DB; font-size: .95rem;}
.sms small {color: #6B756F; display: block; margin-bottom: .2rem;}
</style>
"""


@st.cache_resource
def load_model():
    """Loads the files saved from the notebook. Runs once, then stays in memory."""
    return (joblib.load("isoko_scaler.joblib"), joblib.load("isoko_kmeans.joblib"),
            joblib.load("isoko_pca.joblib"))


@st.cache_data
def load_training_points():
    points = pd.read_csv("training_customers.csv")
    points["Segment"] = points["Cluster"].map(lambda c: SEGMENTS[c]["name"])
    return points


def classify(scaler, kmeans, table):
    """Returns the cluster of each row and its distance to every cluster centre."""
    scaled = scaler.transform(table[FEATURES])       # same scaling as in training
    return kmeans.predict(scaled), kmeans.transform(scaled)


def closeness(distances):
    """Turns the 4 distances into scores that add up to 100: the nearer a centre, the higher its score.
    This is a simple closeness score for display. It is not a probability."""
    weights = 1.0 / (np.asarray(distances) + 0.05) ** 2
    return 100 * weights / weights.sum()


def card(cluster, tag):
    s = SEGMENTS[cluster]
    st.markdown(
        f'<div class="card" style="--c:{s["colour"]}"><div class="tag">{tag}</div>'
        f'<div class="name">{s["icon"]} {s["name"]}</div>'
        f'<div class="line"><b>Who they are:</b> {s["who"]}</div>'
        f'<div class="line"><b>Recommended action:</b> {s["action"]}</div></div>',
        unsafe_allow_html=True)


def closeness_bars(scores):
    rows = ""
    for i in np.argsort(-scores):
        s = SEGMENTS[int(i)]
        rows += (f'<div class="bar-row" style="--c:{s["colour"]}"><div class="bar-label">{s["icon"]} {s["name"]}</div>'
                 f'<div class="bar-track"><div class="bar-fill" style="width:{scores[i]:.0f}%"></div></div>'
                 f'<div class="bar-num">{scores[i]:.0f}%</div></div>')
    st.markdown(rows, unsafe_allow_html=True)


def customer_map(points, you=None):
    """Scatter plot of the 300 training customers on the two principal components, with the new customer on top."""
    base = alt.Chart(points).mark_circle(size=55, opacity=0.55).encode(
        x=alt.X("PC1:Q", title="Customer maturity and loyalty  →"),
        y=alt.Y("PC2:Q", title="Spending power  →"),
        color=alt.Color("Segment:N", scale=alt.Scale(domain=NAMES, range=COLOURS),
                        legend=alt.Legend(orient="bottom", title=None, columns=2, labelLimit=320)),
        tooltip=["Segment", alt.Tooltip("Age:Q", format=".0f"),
                 alt.Tooltip("MonthlyIncome_RWF:Q", format=",.0f", title="Income"),
                 alt.Tooltip("VisitsPerMonth:Q", title="Visits"),
                 alt.Tooltip("AvgBasket_RWF:Q", format=",.0f", title="Basket")],
    )
    if you is None:
        return base.properties(height=380)
    marker = pd.DataFrame({"PC1": [you[0]], "PC2": [you[1]], "label": ["This customer"]})
    star = alt.Chart(marker).mark_point(shape="diamond", size=420, filled=True, color="#111111",
                                        stroke="#FFFFFF", strokeWidth=2).encode(x="PC1:Q", y="PC2:Q", tooltip=["label"])
    text = alt.Chart(marker).mark_text(dy=-22, fontWeight="bold", fontSize=13, color="#111111").encode(
        x="PC1:Q", y="PC2:Q", text="label")
    return (base + star + text).properties(height=380)


def set_example(values):
    for feature, value in zip(FEATURES, values):
        st.session_state["in_" + feature] = type(SLIDERS[feature][3])(value)


# ---------------------------------------------------------------- pages
def page_home(points):
    st.markdown('<div class="hero"><h1>🛍️ Isoko Supermarket: know your customer</h1>'
                '<p>One promotion for everybody did not work. This app places each customer in one of four '
                'segments, so that every customer receives an offer that fits them.</p></div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers studied", "300")
    c2.metric("Segments found", "4")
    c3.metric("Silhouette score", "0.54")
    c4.metric("Methods agreeing", "2 of 2")

    st.subheader("The four segments")
    cols = st.columns(4)
    for i, col in enumerate(cols):
        s = SEGMENTS[i]
        col.markdown(f'<div class="mini" style="--c:{s["colour"]}"><div class="t">{s["icon"]} {s["name"]}</div>'
                     f'<div class="s">{s["size"]} customers</div><div class="s">{s["action"]}</div></div>',
                     unsafe_allow_html=True)

    st.subheader("Every customer on one map")
    st.caption("Each dot is one of the 300 customers used for training. Move the mouse over a dot to see the customer.")
    st.altair_chart(customer_map(points), width="stretch")

    st.subheader("What you can do here")
    st.markdown(
        "- **Find segment:** move the sliders and watch the segment change live, or upload a file of customers.\n"
        "- **The four segments:** compare the groups side by side.\n"
        "- **Guess the segment:** play against the model.\n"
        "- **About the model:** how it was built and where its limits are."
    )
    st.info("The model was trained on simulated data for a practical assessment. It does not describe real people.")


def page_predict(scaler, kmeans, pca, points):
    st.title("Find a customer's segment")
    one, many = st.tabs(["🎚️ One customer (live)", "📂 Many customers (file)"])

    with one:
        st.caption("Start from an example, then move any slider. The result updates immediately.")
        buttons = st.columns(4)
        for col, (label, values) in zip(buttons, EXAMPLES.items()):
            col.button(label, on_click=set_example, args=(values,), width="stretch")

        for feature, (low, high, step, start) in SLIDERS.items():
            st.session_state.setdefault("in_" + feature, start)
        left, right = st.columns(2)
        order = [("Age", left), ("MonthlyIncome_RWF", left), ("VisitsPerMonth", left), ("AvgBasket_RWF", left),
                 ("MoMoPayment_Percent", right), ("Distance_km", right), ("Membership_Months", right)]
        for feature, col in order:
            low, high, step, _ = SLIDERS[feature]
            col.slider(LABELS[feature], low, high, step=step, key="in_" + feature)

        row = pd.DataFrame([[st.session_state["in_" + f] for f in FEATURES]], columns=FEATURES)
        clusters, distances = classify(scaler, kmeans, row)
        cluster = int(clusters[0])
        scores = closeness(distances[0])

        st.divider()
        card(cluster, "This customer belongs to")
        a, b = st.columns([1, 1])
        with a:
            st.markdown("**How close to each segment**")
            closeness_bars(scores)
            st.caption("A closeness score from the distances to the four centres. It is not a probability.")
            if distances[0].min() > 2.5:
                st.warning("This customer is far from every segment centre, so no segment fits them well.")
        with b:
            st.markdown("**Message this customer would receive**")
            st.markdown(f'<div class="sms"><small>SMS preview</small>{SEGMENTS[cluster]["sms"]}</div>',
                        unsafe_allow_html=True)
            st.caption("An example message written for this segment.")

        st.markdown("**Where this customer sits among the 300 training customers**")
        you = pca.transform(scaler.transform(row))[0]
        st.altair_chart(customer_map(points, you), width="stretch")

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
                result.loc[complete, "Segment"] = [SEGMENTS[int(c)]["name"] for c in clusters]
                result.loc[complete, "RecommendedAction"] = [SEGMENTS[int(c)]["action"] for c in clusters]
            st.success(f"{int(complete.sum())} of {len(data)} customers classified.")
            if (~complete).any():
                st.warning(f"{int((~complete).sum())} rows have a missing or invalid value and were not classified.")
            counts = result.loc[complete, "Segment"].value_counts().reindex(NAMES, fill_value=0).reset_index()
            counts.columns = ["Segment", "Customers"]
            st.altair_chart(
                alt.Chart(counts).mark_bar(cornerRadiusEnd=6).encode(
                    x="Customers:Q", y=alt.Y("Segment:N", sort=NAMES, title=None),
                    color=alt.Color("Segment:N", scale=alt.Scale(domain=NAMES, range=COLOURS), legend=None),
                    tooltip=["Segment", "Customers"]).properties(height=190),
                width="stretch")
            st.dataframe(result, hide_index=True, width="stretch")
            st.download_button("Download the results", result.to_csv(index=False),
                               "customers_with_segments.csv", "text/csv")


def page_segments(scaler, kmeans):
    st.title("The four segments")
    st.write("Each segment is a group of customers who resemble each other. Choose one to see what makes it different.")
    choice = st.radio("Segment", NAMES, horizontal=True, label_visibility="collapsed",
                      format_func=lambda n: f'{SEGMENTS[NAMES.index(n)]["icon"]} {n}')
    cluster = NAMES.index(choice)
    card(cluster, f"Cluster {cluster}  |  {SEGMENTS[cluster]['size']} of 300 customers")

    centre = kmeans.cluster_centers_[cluster]
    real = scaler.inverse_transform(kmeans.cluster_centers_)[cluster]
    profile = pd.DataFrame({"Feature": [LABELS[f] for f in FEATURES], "Difference": centre.round(2),
                            "Average in this segment": [f"{v:,.1f}" for v in real],
                            "Direction": ["Above average" if v >= 0 else "Below average" for v in centre]})
    st.markdown("**Compared with the average customer** (0 = average; bars to the right are above it)")
    st.altair_chart(
        alt.Chart(profile).mark_bar(cornerRadius=5).encode(
            x=alt.X("Difference:Q", title="Standard deviations from the average customer",
                    scale=alt.Scale(domain=[-2, 2])),
            y=alt.Y("Feature:N", sort=None, title=None),
            color=alt.Color("Direction:N", scale=alt.Scale(domain=["Above average", "Below average"],
                                                           range=[SEGMENTS[cluster]["colour"], "#B9B4A3"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Feature", "Average in this segment", "Difference"]).properties(height=280),
        width="stretch")

    st.subheader("All four side by side")
    table = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_),
                         columns=[LABELS[f] for f in FEATURES]).round(1)
    table.insert(0, "Segment", [f'{SEGMENTS[i]["icon"]} {NAMES[i]}' for i in range(4)])
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("These values are the cluster centres, read from the deployed model and converted back to real units.")


def new_quiz_customer(points):
    st.session_state["quiz_row"] = int(np.random.default_rng().integers(len(points)))
    st.session_state["quiz_answered"] = False


def page_quiz(points):
    st.title("Guess the segment")
    st.write("Here is one customer. Read the details, choose the segment you think fits, "
             "then see what the model says.")
    st.session_state.setdefault("quiz_score", 0)
    st.session_state.setdefault("quiz_played", 0)
    if "quiz_row" not in st.session_state:
        new_quiz_customer(points)
    customer = points.iloc[st.session_state["quiz_row"]]

    c = st.columns(4)
    c[0].metric("Age", f'{customer["Age"]:.0f}')
    c[1].metric("Income (RWF)", f'{customer["MonthlyIncome_RWF"]:,.0f}')
    c[2].metric("Visits / month", f'{customer["VisitsPerMonth"]:.0f}')
    c[3].metric("Basket (RWF)", f'{customer["AvgBasket_RWF"]:,.0f}')
    c = st.columns(4)
    c[0].metric("MoMo payments", f'{customer["MoMoPayment_Percent"]:.0f}%')
    c[1].metric("Distance", f'{customer["Distance_km"]:.1f} km')
    c[2].metric("Member for", f'{customer["Membership_Months"]:.0f} months')
    c[3].metric("Your score", f'{st.session_state["quiz_score"]} / {st.session_state["quiz_played"]}')

    guess = st.radio("Which segment is this customer?", NAMES, index=None,
                     format_func=lambda n: f'{SEGMENTS[NAMES.index(n)]["icon"]} {n}',
                     disabled=st.session_state["quiz_answered"], key=f'guess_{st.session_state["quiz_row"]}')
    left, right = st.columns(2)
    if left.button("Check my answer", type="primary", width="stretch",
                   disabled=guess is None or st.session_state["quiz_answered"]):
        st.session_state["quiz_answered"] = True
        st.session_state["quiz_played"] += 1
        if NAMES.index(guess) == int(customer["Cluster"]):
            st.session_state["quiz_score"] += 1
        st.rerun()
    right.button("Next customer", on_click=new_quiz_customer, args=(points,), width="stretch")

    if st.session_state["quiz_answered"]:
        truth = int(customer["Cluster"])
        if guess is not None and NAMES.index(guess) == truth:
            st.success("Correct. You agree with the model.")
        else:
            st.error("Not this time. The model placed this customer in another segment.")
        card(truth, "The model's answer")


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
        "- The notebook saved the scaler (`isoko_scaler.joblib`) and the model (`isoko_kmeans.joblib`).\n"
        "- The app loads them once when it starts. It does **not** train anything.\n"
        "- For each customer it applies the saved scaling, then finds the nearest of the 4 saved cluster centres.\n"
        "- The map uses a saved PCA (`isoko_pca.joblib`) only to draw the customer in two dimensions. "
        "PCA does not decide the segment."
    )
    st.subheader("What the deployed model contains")
    c1, c2 = st.columns(2)
    c1.metric("Clusters", int(kmeans.n_clusters))
    c2.metric("Features", int(kmeans.cluster_centers_.shape[1]))
    st.write("Average and spread of each feature, as learned by the scaler:")
    st.dataframe(
        pd.DataFrame({"Feature": [LABELS[f] for f in FEATURES],
                      "Mean": scaler.mean_.round(1), "Standard deviation": scaler.scale_.round(1)}),
        hide_index=True, width="stretch")
    st.subheader("Limits")
    st.markdown(
        "- The training data is simulated, so real customers would be less neatly separated.\n"
        "- The model gives every customer a segment, even an unusual one. The app warns when a customer is far "
        "from every centre.\n"
        "- The closeness scores are a display aid built from distances. They are not probabilities.\n"
        "- Customer habits change, so the model should be retrained on fresh data every few months, "
        "and the segment names checked again after each retraining."
    )
    st.caption("Practical CAT, Unsupervised Learning. IGIHOZO Bienvenue (26RP00279), RP Kigali College.")


# ---------------------------------------------------------------- navigation
st.set_page_config(page_title="Isoko customer segments", page_icon="🛍️", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
scaler, kmeans, pca = load_model()
points = load_training_points()

st.sidebar.markdown("## 🛍️ Isoko segments")
page = st.sidebar.radio("Menu", ["Home", "Find segment", "The four segments", "Guess the segment", "About the model"])
st.sidebar.divider()
st.sidebar.caption("K-Means model with 4 segments, trained on simulated data.\n\nIGIHOZO Bienvenue · 26RP00279")

if page == "Home":
    page_home(points)
elif page == "Find segment":
    page_predict(scaler, kmeans, pca, points)
elif page == "The four segments":
    page_segments(scaler, kmeans)
elif page == "Guess the segment":
    page_quiz(points)
else:
    page_about(scaler, kmeans)
