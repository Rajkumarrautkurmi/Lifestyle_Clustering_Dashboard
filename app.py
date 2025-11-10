# --------------------------------------------------------
# 🧩 LIFESTYLE CLUSTERING APP — TRAIN & DASHBOARD VERSION
# --------------------------------------------------------
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# --------------------------------------------------------
# Step 1: Load and Train Model if Not Found
# --------------------------------------------------------
MODEL_FILES = ["scaler.pkl", "kmeans_model.pkl", "training_columns.pkl"]

if not all(os.path.exists(f) for f in MODEL_FILES):
    st.sidebar.warning("⚙️ Training models for the first time...")

    # Load your dataset
    df = pd.read_csv("UROP_Expanded.csv")

    # Select numeric features only for clustering
    numeric_df = df.select_dtypes(include=["int64", "float64"]).copy()
    numeric_df = numeric_df.fillna(numeric_df.median())

    # Normalize
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(numeric_df)

    # Train KMeans
    kmeans = KMeans(n_clusters=4, random_state=42)
    clusters = kmeans.fit_predict(scaled_data)
    silhouette = silhouette_score(scaled_data, clusters)

    # Save models
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(kmeans, "kmeans_model.pkl")
    joblib.dump(list(numeric_df.columns), "training_columns.pkl")

    st.sidebar.success(f"✅ Model trained successfully (Silhouette = {silhouette:.2f})")

# --------------------------------------------------------
# Step 2: Load Trained Model
# --------------------------------------------------------
scaler = joblib.load("scaler.pkl")
kmeans = joblib.load("kmeans_model.pkl")
training_columns = joblib.load("training_columns.pkl")

# --------------------------------------------------------
# Cluster Labels
# --------------------------------------------------------
cluster_labels = {
    0: "Tech-Savvy, Indoors-Oriented — High screen time, high electricity use",
    1: "Active Lifestyle, Low Digital Dependence — Low screen time, high physical activity",
    2: "Budget-Conscious Family — Low expense, moderate energy use",
    3: "Entertainment-Oriented — High OTT/TV usage, late-night sleep"
}

# --------------------------------------------------------
# Dropdown Options (simplified for key features)
# --------------------------------------------------------
options = {
    'Monthly household expenditure (₹)': [5000,10000,15000,20000,25000,30000,40000],
    'Electricity consumption per month (kWh)': [100,150,200,250,300,400,500,600],
    'Monthly electricity bill (₹)': [400,600,800,1000,1200,1500,2000,3000],
    'Digital device ownership at home (enter number of devices) [Smartphones]': [1,2,3,4,5,6],
    'Digital device ownership at home (enter number of devices) [Laptops/PCs]': [0,1,2,3,4],
    'Digital device ownership at home (enter number of devices) [Smart TVs/Tablets]': [0,1,2,3],
    'TV/OTT (collective household usage per day in hr/day)': [0,1,2,3,4,5,6,7,8,9,10],
    'Physical activity/exercise (days/week)': [0,1,2,3,4,5,6,7],
    'Total Screen Time (hr/day)': [0,2,4,6,8,10,12],
}

# --------------------------------------------------------
# Sample Profiles
# --------------------------------------------------------
sample_profiles = {
    "Tech-Savvy, Indoors-Oriented": {
        'Monthly household expenditure (₹)': 25000,
        'Electricity consumption per month (kWh)': 400,
        'Monthly electricity bill (₹)': 1500,
        'Digital device ownership at home (enter number of devices) [Smartphones]': 4,
        'Digital device ownership at home (enter number of devices) [Laptops/PCs]': 2,
        'Digital device ownership at home (enter number of devices) [Smart TVs/Tablets]': 2,
        'TV/OTT (collective household usage per day in hr/day)': 6,
        'Physical activity/exercise (days/week)': 1,
        'Total Screen Time (hr/day)': 9
    },
    "Active Lifestyle, Low Digital Dependence": {
        'Monthly household expenditure (₹)': 18000,
        'Electricity consumption per month (kWh)': 200,
        'Monthly electricity bill (₹)': 800,
        'Digital device ownership at home (enter number of devices) [Smartphones]': 2,
        'Digital device ownership at home (enter number of devices) [Laptops/PCs]': 1,
        'Digital device ownership at home (enter number of devices) [Smart TVs/Tablets]': 1,
        'TV/OTT (collective household usage per day in hr/day)': 1,
        'Physical activity/exercise (days/week)': 5,
        'Total Screen Time (hr/day)': 3
    },
    "Budget-Conscious Family": {
        'Monthly household expenditure (₹)': 10000,
        'Electricity consumption per month (kWh)': 220,
        'Monthly electricity bill (₹)': 700,
        'Digital device ownership at home (enter number of devices) [Smartphones]': 2,
        'Digital device ownership at home (enter number of devices) [Laptops/PCs]': 0,
        'Digital device ownership at home (enter number of devices) [Smart TVs/Tablets]': 1,
        'TV/OTT (collective household usage per day in hr/day)': 2,
        'Physical activity/exercise (days/week)': 2,
        'Total Screen Time (hr/day)': 4
    },
    "Entertainment-Oriented": {
        'Monthly household expenditure (₹)': 20000,
        'Electricity consumption per month (kWh)': 350,
        'Monthly electricity bill (₹)': 1200,
        'Digital device ownership at home (enter number of devices) [Smartphones]': 3,
        'Digital device ownership at home (enter number of devices) [Laptops/PCs]': 1,
        'Digital device ownership at home (enter number of devices) [Smart TVs/Tablets]': 2,
        'TV/OTT (collective household usage per day in hr/day)': 8,
        'Physical activity/exercise (days/week)': 1,
        'Total Screen Time (hr/day)': 8
    }
}

# --------------------------------------------------------
# Prediction Function
# --------------------------------------------------------
def predict_cluster(user_dict):
    user_df = pd.DataFrame([user_dict])
    user_df = user_df.reindex(columns=training_columns, fill_value=0)
    scaled_input = scaler.transform(user_df)
    return int(kmeans.predict(scaled_input)[0])

# --------------------------------------------------------
# Streamlit App
# --------------------------------------------------------
st.sidebar.title("📊 Navigation")
mode = st.sidebar.radio("Select Mode", ["Prediction Form", "Predefined Profiles", "About Project"])

# --- Prediction Form ---
if mode == "Prediction Form":
    st.title("🏠 Lifestyle Cluster Prediction")
    st.write("Select your household details:")

    user_input = {}
    with st.form("form"):
        for col, vals in options.items():
            user_input[col] = st.selectbox(col, vals)
        submitted = st.form_submit_button("🔍 Predict Cluster")

    if submitted:
        cluster = predict_cluster(user_input)
        st.success(f"🎯 Predicted Cluster: {cluster}")
        st.info(f"🏷️ Lifestyle Group: {cluster_labels[cluster]}")

# --- Predefined Profiles ---
elif mode == "Predefined Profiles":
    st.header("🧠 Predefined Lifestyle Profiles")
    if st.button("📊 Compare All Profiles"):
        results = []
        for name, profile in sample_profiles.items():
            cluster = predict_cluster(profile)
            results.append({
                "Profile": name,
                "Cluster": f"Cluster {cluster}",
                "Lifestyle": cluster_labels[cluster]
            })
        st.dataframe(pd.DataFrame(results))

# --- About Section ---
else:
    st.title("📘 Lifestyle Clustering Project")

    st.markdown("""
    ## 🎯 **Objective**
    This project aims to **analyze and segment households or individuals** based on their  
    **spending patterns, digital behavior, and lifestyle characteristics**.  
    By using **unsupervised machine learning (K-Means clustering)**,  
    the system groups people into meaningful lifestyle clusters for  
    better understanding of behavioral trends in digital and physical habits.

    ---

    ## ⚙️ **Tools & Technologies Used**
    - 🧠 **Python (v3.x)** — Core programming language  
    - 📊 **Pandas & NumPy** — Data preprocessing and manipulation  
    - ⚖️ **Scikit-learn (sklearn)** — Used for:
        - MinMaxScaler (Normalization)
        - KMeans (Clustering)
        - Silhouette Score (Model evaluation)
    - 🧱 **Streamlit** — Interactive dashboard for visualization and testing  
    - 💾 **Joblib** — Model saving/loading  
    - 🧮 **Matplotlib** — For exploratory visualization during model development  

    ---

    ## 🧩 **Clusters Identified**
    1️⃣ **Tech-Savvy, Indoors-Oriented** — High screen time, high electricity use  
    2️⃣ **Active Lifestyle, Low Digital Dependence** — High physical activity, low screen time  
    3️⃣ **Budget-Conscious Family** — Moderate spending and digital activity  
    4️⃣ **Entertainment-Oriented** — High OTT/TV usage, late-night sleep patterns  

    ---

    ## 🔍 **Methodology Overview**
    1. **Dataset Preparation** — Based on digital usage and lifestyle attributes  
    2. **Feature Normalization** using MinMaxScaler  
    3. **Clustering** using K-Means (k = 4 determined empirically)  
    4. **Evaluation** via Silhouette Score  
    5. **Interactive Visualization** with Streamlit Dashboard  

    ---

    ## 👥 **Project Team**
    - 👨‍💻 **Rajat Baranwal**  
    - 👨‍💻 **Suraj Kushwaha**  
    - 👨‍💻 **Brijesh Kumar Jha**  
    - 👨‍💻 **Raj Kumar Raut Kurmi**

    🗓️ **Date:** October 29, 2025  
    🏫 **Project Title:** Lifestyle Clustering and Behavioral Pattern Analysis  
    """)

    st.info("💡 This dashboard allows both manual prediction and predefined lifestyle testing for real-time cluster visualization.")
