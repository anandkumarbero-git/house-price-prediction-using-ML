# ==============================================================
# CALIFORNIA HOUSE PRICE PREDICTION SYSTEM
# COMPLETE END-TO-END MACHINE LEARNING APPLICATION
#
# Dataset: 100,000+ Self-Generated Synthetic Records
# Algorithm: Random Forest Regression
# Frontend: Streamlit
# ==============================================================

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==============================================================
# 1. PAGE CONFIGURATION
# ==============================================================

st.set_page_config(
    page_title="California House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 California House Price Prediction System")

st.markdown(
    "### End-to-End Machine Learning Application"
)

st.write(
    "Generate housing data, analyze property trends, "
    "train a Machine Learning model and predict house prices."
)

st.markdown("---")


# ==============================================================
# 2. CONFIGURATION
# ==============================================================

DATASET_FILE = "california_housing_100k.csv"
MODEL_FILE = "house_price_model.pkl"

N_RECORDS = 100000

CITIES = [
    "Los Angeles",
    "San Francisco",
    "San Diego",
    "San Jose",
    "Sacramento",
    "Fresno"
]

CITY_INFO = {
    "Los Angeles": (34.0522, -118.2437, 180000),
    "San Francisco": (37.7749, -122.4194, 450000),
    "San Diego": (32.7157, -117.1611, 250000),
    "San Jose": (37.3382, -121.8863, 350000),
    "Sacramento": (38.5816, -121.4944, 100000),
    "Fresno": (36.7378, -119.7871, 50000)
}

FEATURES = [
    "City",
    "Latitude",
    "Longitude",
    "Bedrooms",
    "Bathrooms",
    "House_Size_Sqft",
    "Lot_Size_Sqft",
    "Year_Built",
    "Parking_Spaces",
    "Distance_To_City_Center_Km",
    "Median_Income_USD"
]

TARGET = "Price_USD"


# ==============================================================
# 3. SELF-CREATED DATASET GENERATOR
# ==============================================================

@st.cache_data(show_spinner=False)
def generate_dataset(n=100000):

    rng = np.random.default_rng(42)

    # Generate city distribution
    city_weights = [
        0.25, 0.20, 0.18, 0.15, 0.12, 0.10
    ]

    city = rng.choice(
        CITIES,
        size=n,
        p=city_weights
    )

    # Convert city names into numeric indexes
    city_index = np.array([
        CITIES.index(c) for c in city
    ])

    # Generate geographical coordinates
    city_latitudes = np.array([
        CITY_INFO[c][0] for c in CITIES
    ])

    city_longitudes = np.array([
        CITY_INFO[c][1] for c in CITIES
    ])

    city_premiums = np.array([
        CITY_INFO[c][2] for c in CITIES
    ])

    latitude = (
        city_latitudes[city_index]
        + rng.normal(0, 0.08, n)
    )

    longitude = (
        city_longitudes[city_index]
        + rng.normal(0, 0.08, n)
    )

    premium = city_premiums[city_index]

    # Generate property characteristics
    bedrooms = rng.integers(1, 7, n)

    bathrooms = rng.integers(1, 5, n)

    house_size = rng.integers(500, 5001, n)

    lot_size = rng.integers(1000, 15001, n)

    year_built = rng.integers(1950, 2027, n)

    parking = rng.integers(0, 5, n)

    distance = rng.uniform(1, 40, n)

    income = rng.uniform(25000, 180000, n)

    # Calculate synthetic house prices
    noise = rng.normal(0, 50000, n)

    price = (
        120000
        + house_size * 180
        + bedrooms * 18000
        + bathrooms * 22000
        + lot_size * 5
        + parking * 12000
        + income * 0.65
        + premium
        - (2026 - year_built) * 1200
        - distance * 2500
        + noise
    )

    price = np.clip(
        price,
        100000,
        3000000
    )

    # Create complete dataset
    df = pd.DataFrame({

        "City": city,

        "Latitude": latitude.round(5),

        "Longitude": longitude.round(5),

        "Bedrooms": bedrooms,

        "Bathrooms": bathrooms,

        "House_Size_Sqft": house_size,

        "Lot_Size_Sqft": lot_size,

        "Year_Built": year_built,

        "Parking_Spaces": parking,

        "Distance_To_City_Center_Km": distance.round(2),

        "Median_Income_USD": income.round(2),

        "Price_USD": price.round(2)

    })

    return df


# ==============================================================
# 4. GENERATE AND SAVE DATASET
# ==============================================================

with st.spinner(
    "Generating 100,000 synthetic housing records..."
):

    df = generate_dataset(N_RECORDS)

    df.to_csv(
        DATASET_FILE,
        index=False
    )

st.success(
    f"Successfully generated {len(df):,} housing records!"
)


# ==============================================================
# 5. DATA PREPROCESSING
# ==============================================================

@st.cache_data
def preprocess_data(data):

    data = data.copy()

    data.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    data.drop_duplicates(inplace=True)

    data.dropna(
        subset=FEATURES + [TARGET],
        inplace=True
    )

    return data


df = preprocess_data(df)

X = df[FEATURES]
y = df[TARGET]

categorical_features = ["City"]

numeric_features = [
    col for col in FEATURES
    if col not in categorical_features
]


# ==============================================================
# 6. MACHINE LEARNING MODEL TRAINING
# ==============================================================

@st.cache_resource
def train_model(data):

    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "city",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "numeric",
                "passthrough",
                numeric_features
            )
        ]
    )

    pipeline = Pipeline([

        ("preprocessor", preprocessor),

        ("model", RandomForestRegressor(
            n_estimators=60,
            max_depth=16,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))

    ])

    pipeline.fit(
        X_train,
        y_train
    )

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test,
        predictions
    )

    return (
        pipeline,
        X_test,
        y_test,
        predictions,
        mae,
        mse,
        rmse,
        r2
    )


with st.spinner(
    "Training Random Forest Machine Learning Model..."
):

    (
        model,
        X_test,
        y_test,
        predictions,
        mae,
        mse,
        rmse,
        r2
    ) = train_model(df)

    # Save trained model
    joblib.dump(model, MODEL_FILE)

st.success("Machine Learning model trained successfully!")


# ==============================================================
# 7. SIDEBAR NAVIGATION
# ==============================================================

st.sidebar.title("🏠 California Housing AI")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate Dashboard",

    [
        "Dashboard",
        "Dataset Explorer",
        "Data Analysis",
        "Model Performance",
        "House Price Prediction",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.metric(
    "Total Dataset Records",
    f"{len(df):,}"
)

st.sidebar.write(
    "Model: Random Forest Regression"
)

st.sidebar.write(
    "Dataset: Self-Generated Synthetic Data"
)


# ==============================================================
# 8. DASHBOARD
# ==============================================================

if page == "Dashboard":

    st.header("📊 Project Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    col2.metric(
        "Average House Price",
        f"${df[TARGET].mean():,.0f}"
    )

    col3.metric(
        "Model R² Score",
        f"{r2:.4f}"
    )

    col4.metric(
        "Cities Covered",
        df["City"].nunique()
    )

    st.markdown("---")

    st.subheader("Average House Price by City")

    city_prices = df.groupby("City")[
        TARGET
    ].mean().sort_values()

    fig, ax = plt.subplots(figsize=(10, 5))

    city_prices.plot(
        kind="bar",
        ax=ax
    )

    ax.set_ylabel("Average Price (USD)")
    ax.set_xlabel("California Cities")
    ax.tick_params(axis="x", rotation=30)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("House Price Distribution")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        df[TARGET],
        bins=40,
        edgecolor="black"
    )

    ax.set_xlabel("House Price (USD)")
    ax.set_ylabel("Number of Houses")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )


# ==============================================================
# 9. DATASET EXPLORER
# ==============================================================

elif page == "Dataset Explorer":

    st.header("📁 Dataset Explorer")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Rows",
        f"{df.shape[0]:,}"
    )

    col2.metric(
        "Total Columns",
        df.shape[1]
    )

    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    st.subheader("Complete Dataset Preview")

    st.dataframe(
        df.head(100),
        use_container_width=True
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.subheader("Missing Values")

    st.dataframe(
        df.isnull().sum().rename("Missing Values")
    )

    st.subheader("City Distribution")

    st.dataframe(
        df["City"].value_counts()
    )

    st.subheader("Download Generated Dataset")

    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download 100,000 Records CSV",
        data=csv_data,
        file_name=DATASET_FILE,
        mime="text/csv"
    )


# ==============================================================
# 10. EXPLORATORY DATA ANALYSIS
# ==============================================================

elif page == "Data Analysis":

    st.header("📈 Exploratory Data Analysis")

    # Chart 1: Price distribution
    st.subheader("1. House Price Distribution")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        df[TARGET],
        bins=50,
        edgecolor="black"
    )

    ax.set_xlabel("Price (USD)")
    ax.set_ylabel("Frequency")

    st.pyplot(fig)
    plt.close(fig)

    # Chart 2: City price comparison
    st.subheader("2. City-wise Average Price")

    city_prices = df.groupby("City")[
        TARGET
    ].mean()

    fig, ax = plt.subplots(figsize=(10, 5))

    city_prices.plot(
        kind="bar",
        ax=ax
    )

    ax.set_ylabel("Average Price (USD)")
    ax.tick_params(axis="x", rotation=30)

    st.pyplot(fig)
    plt.close(fig)

    # Chart 3: House size vs price
    st.subheader("3. House Size vs House Price")

    sample = df.sample(
        3000,
        random_state=42
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.scatter(
        sample["House_Size_Sqft"],
        sample[TARGET],
        alpha=0.4
    )

    ax.set_xlabel("House Size (Sqft)")
    ax.set_ylabel("House Price (USD)")

    st.pyplot(fig)
    plt.close(fig)

    # Chart 4: Correlation heatmap
    st.subheader("4. Correlation Heatmap")

    corr = df[
        numeric_features + [TARGET]
    ].corr()

    fig, ax = plt.subplots(figsize=(12, 8))

    image = ax.imshow(
        corr,
        cmap="coolwarm",
        aspect="auto"
    )

    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(
        corr.columns,
        rotation=90
    )

    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)

    fig.colorbar(image)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# ==============================================================
# 11. MODEL PERFORMANCE
# ==============================================================

elif page == "Model Performance":

    st.header("🤖 Model Performance Evaluation")

    st.write(
        "Algorithm: Random Forest Regression"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("MAE", f"${mae:,.2f}")

    col2.metric("MSE", f"{mse:,.2f}")

    col3.metric("RMSE", f"${rmse:,.2f}")

    col4.metric("R² Score", f"{r2:.4f}")

    st.markdown("---")

    st.subheader("Actual vs Predicted Prices")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(
        y_test,
        predictions,
        alpha=0.35
    )

    lower = min(
        y_test.min(),
        predictions.min()
    )

    upper = max(
        y_test.max(),
        predictions.max()
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--"
    )

    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Feature Importance")

    regressor = model.named_steps["model"]

    feature_names = (
        model.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    importance_df = pd.DataFrame({

        "Feature": feature_names,

        "Importance": regressor.feature_importances_

    }).sort_values(
        "Importance",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    top_features = importance_df.head(12)

    ax.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    ax.invert_yaxis()

    ax.set_xlabel("Importance")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Model Information")

    st.write("Training Records:", len(df) * 0.8)

    st.write("Testing Records:", len(df) * 0.2)

    st.write("Algorithm: Random Forest Regressor")

    st.write("Number of Trees: 60")

    st.success(
        f"Model saved as {MODEL_FILE}"
    )

    with open(MODEL_FILE, "rb") as file:

        st.download_button(
            "⬇️ Download Trained Model",
            data=file,
            file_name=MODEL_FILE
        )


# ==============================================================
# 12. HOUSE PRICE PREDICTION
# ==============================================================

elif page == "House Price Prediction":

    st.header("🏡 Predict Your House Price")

    st.write(
        "Enter property details to estimate a house price."
    )

    with st.form("house_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            selected_city = st.selectbox(
                "Select City",
                CITIES
            )

            bedrooms = st.slider(
                "Number of Bedrooms",
                1, 6, 3
            )

            bathrooms = st.slider(
                "Number of Bathrooms",
                1, 4, 2
            )

            house_size = st.slider(
                "House Size (Sqft)",
                500, 5000, 1800, step=100
            )

            lot_size = st.slider(
                "Lot Size (Sqft)",
                1000, 15000, 4000, step=500
            )

        with col2:

            year_built = st.slider(
                "Year Built",
                1950, 2026, 2010
            )

            parking = st.slider(
                "Parking Spaces",
                0, 4, 2
            )

            distance = st.slider(
                "Distance from City Center (Km)",
                1.0, 40.0, 10.0
            )

            income = st.slider(
                "Median Income (USD)",
                25000, 180000, 75000, step=5000
            )

        submit = st.form_submit_button(
            "🔮 Predict House Price",
            use_container_width=True
        )

    if submit:

        latitude, longitude, premium = CITY_INFO[
            selected_city
        ]

        input_data = pd.DataFrame([{

            "City": selected_city,

            "Latitude": latitude,

            "Longitude": longitude,

            "Bedrooms": bedrooms,

            "Bathrooms": bathrooms,

            "House_Size_Sqft": house_size,

            "Lot_Size_Sqft": lot_size,

            "Year_Built": year_built,

            "Parking_Spaces": parking,

            "Distance_To_City_Center_Km": distance,

            "Median_Income_USD": income

        }])

        predicted_price = model.predict(
            input_data
        )[0]

        st.markdown("---")

        st.success("Prediction completed successfully!")

        st.metric(
            "Estimated House Price",
            f"${predicted_price:,.2f}"
        )

        st.write("Selected City:", selected_city)

        st.write("House Size:", house_size, "Sqft")

        st.write("Bedrooms:", bedrooms)

        st.write("Bathrooms:", bathrooms)

        st.info(
            "This estimate is generated by a model trained on "
            "synthetic data. It is not an actual market valuation."
        )


# ==============================================================
# 13. ABOUT PROJECT
# ==============================================================

elif page == "About Project":

    st.header("ℹ️ About This Project")

    st.subheader(
        "California House Price Prediction System"
    )

    st.write("""
    This project demonstrates a complete Machine Learning workflow.

    The application independently generates 100,000 synthetic
    housing records across six famous California cities.

    PROJECT WORKFLOW:

    1. Synthetic Dataset Generation
    2. Data Cleaning
    3. Data Preprocessing
    4. Exploratory Data Analysis
    5. Feature Encoding
    6. Random Forest Model Training
    7. Model Evaluation
    8. Model Saving
    9. Interactive House Price Prediction

    TECHNOLOGIES:

    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Scikit-learn
    - Streamlit
    - Joblib

    DATASET:
    100,000 Synthetic Records

    ALGORITHM:
    Random Forest Regression

    TARGET:
    House Price in USD
    """)

    st.warning(
        "The dataset is synthetic and is not actual "
        "California property transaction data."
    )


# ==============================================================
# 14. FOOTER
# ==============================================================

st.markdown("---")

st.markdown(
    "<center>California House Price Prediction System"
    " | End-to-End Machine Learning Project</center>",
    unsafe_allow_html=True
)