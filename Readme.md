🏡 California House Price Prediction

End-to-End Machine Learning Application | Python | Scikit-learn | Streamlit

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Random%20Forest-success" />
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Dataset-100K%20Records-orange" />
  <img src="https://img.shields.io/badge/Deployment-Live-brightgreen" />
</p><p align="center">
  An interactive end-to-end Machine Learning application that predicts estimated house prices based on property characteristics using Random Forest Regression.
</p><p align="center">
  <a href="https://housepriceprediction-anandkumarbero.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_LIVE_DEMO-Try_Application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  </a>
  <a href="https://github.com/anandkumarbero-git/California-House-Price-Prediction">
    <img src="https://img.shields.io/badge/GitHub-View_Repository-181717?style=for-the-badge&logo=github&logoColor=white" />
  </a>
</p>---

🌐 Live Application

Try the deployed application:

🔗 https://housepriceprediction-anandkumarbero.streamlit.app/

Explore the interactive dashboard, generated dataset, data visualizations, model performance, and house price prediction interface.

---

📌 Project Overview

The California House Price Prediction System is an end-to-end Machine Learning project developed using Python and Streamlit.

The application automatically generates a synthetic dataset containing 100,000 housing records, performs data preprocessing and exploratory data analysis, trains a Random Forest Regression model, evaluates model performance, and provides an interactive interface for estimating property prices.

This project demonstrates the complete Machine Learning lifecycle, from dataset generation to deployment as an interactive web application.

«⚠️ Data Disclaimer: This project uses synthetically generated housing data for educational and demonstration purposes. It does not represent actual California real-estate market records, and its predictions should not be used for real property valuations.»

---

✨ Key Features

- 🏘️ 100,000 Synthetic Records: Automatically generates a large housing dataset.
- 🧹 Data Preprocessing: Handles missing values, duplicates, and invalid values.
- 📊 Exploratory Data Analysis: Visualizes housing prices, property sizes, city distributions, and correlations.
- 🤖 Machine Learning: Implements Random Forest Regression.
- 📈 Model Evaluation: Calculates MAE, MSE, RMSE, and R².
- 🏙️ Multiple Locations: Includes six California cities.
- 🎯 Interactive Prediction: Estimates house prices using user-provided property details.
- 📉 Feature Importance: Displays the features contributing to model predictions.
- 🌐 Interactive Dashboard: Built using Streamlit.
- 💾 Model Serialization: Saves the trained model using Joblib.

---

🏗️ Project Architecture

                  ┌──────────────────────┐
                  │   Dataset Generation │
                  │   100,000 Records    │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │  Data Preprocessing  │
                  │ Cleaning & Validation│
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │ Exploratory Data     │
                  │ Analysis (EDA)       │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │ Feature Encoding     │
                  │ & Transformation     │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │ Random Forest        │
                  │ Regression Model     │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │ Model Evaluation     │
                  │ MAE, MSE, RMSE, R²   │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │ Streamlit Web App    │
                  │ Dashboard & Predict  │
                  └──────────────────────┘

---

🛠️ Technologies & Tools

Technology| Purpose
Python| Core programming language
NumPy| Numerical operations and dataset generation
Pandas| Data manipulation and preprocessing
Scikit-learn| Machine Learning pipeline
Random Forest| Regression algorithm
Matplotlib| Data visualization
Streamlit| Interactive web application
Joblib| Model serialization
Git & GitHub| Version control and source code hosting

---

📂 Dataset Information

The application automatically generates a synthetic dataset containing 100,000 housing records.

Dataset Features

Feature| Description
City| California city
Latitude| Geographic latitude
Longitude| Geographic longitude
Bedrooms| Number of bedrooms
Bathrooms| Number of bathrooms
House_Size_Sqft| Property area
Lot_Size_Sqft| Land area
Year_Built| Construction year
Parking_Spaces| Available parking
Distance_To_City_Center_Km| Distance from city centre
Median_Income_USD| Synthetic median income feature
Price_USD| Generated target variable

Cities Included

- Los Angeles
- San Francisco
- San Diego
- San Jose
- Sacramento
- Fresno

Dataset generation: The dataset is generated automatically within "app.py", so no external dataset download is required to start the application.

---

⚙️ Machine Learning Workflow

1. Dataset Generation

- Generate 100,000 synthetic housing records.
- Use NumPy for randomized feature generation.
- Create a target variable representing estimated property prices.

2. Data Preprocessing

- Handle missing and infinite values.
- Remove duplicate records.
- Separate input features and target variable.
- Encode categorical city information.

3. Exploratory Data Analysis (EDA)

- Housing price distribution.
- Average price by city.
- House size versus price.
- Feature correlation analysis.

4. Model Training

- Random Forest Regression.
- Training and testing data split.
- Feature transformation using Scikit-learn preprocessing tools.

5. Model Evaluation

The model is evaluated using:

Metric| Description
MAE| Mean Absolute Error
MSE| Mean Squared Error
RMSE| Root Mean Squared Error
R²| Coefficient of Determination

6. Interactive Deployment

- Streamlit dashboard.
- Dataset exploration.
- Model performance visualization.
- Interactive property price prediction.

---

📊 Model Evaluation

The application calculates model performance metrics after training.

- MAE: Measures average absolute prediction error.
- MSE: Measures average squared prediction error.
- RMSE: Measures prediction error in the target variable's units.
- R² Score: Measures the proportion of variance explained by the model.

Actual evaluation values are generated dynamically when the model trains. No performance values are hardcoded in this README.

---

🚀 Installation & Setup

Follow these instructions to run the application locally.

Step 1: Clone the Repository

git clone https://github.com/anandkumarbero-git/house-price-prediction-using-ML.git

Step 2: Navigate to the Project Directory

cd California-House-Price-Prediction

Step 3: Create a Virtual Environment

python -m venv venv

Activate the environment:

Windows:

venv\Scripts\activate

Linux / macOS:

source venv/bin/activate

Step 4: Install Dependencies

python -m pip install -r requirements.txt

Step 5: Run the Application

python -m streamlit run app.py

Open your browser:

http://localhost:8501

---

📁 Project Structure

California-House-Price-Prediction/
│
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── .gitignore              # Excluded generated files
│
├── california_housing_100k.csv  # Generated dataset
└── house_price_model.pkl        # Generated trained model

The CSV and model files are generated at runtime and are excluded from GitHub using ".gitignore".

---

🔮 Future Improvements

- Integrate a real-world housing dataset.
- Experiment with XGBoost and Gradient Boosting.
- Implement hyperparameter optimization.
- Add cross-validation.
- Improve model monitoring.
- Add more interactive visualizations.
- Explore advanced cloud-based ML deployment.

---

🎓 Learning Outcomes

Through this project, I gained practical experience in:

- End-to-end Machine Learning development.
- Synthetic dataset generation.
- Data cleaning and feature preprocessing.
- Exploratory Data Analysis.
- Regression model development.
- Model evaluation and visualization.
- Building interactive ML applications.
- Deploying applications using Streamlit Community Cloud.

---

👨‍💻 Author

Anand Kumar

B.Tech Student | AI & ML Enthusiast | Generative AI Explorer | Full-Stack Developer

<p>
  <a href="https://github.com/anandkumarbero-git">
    <img src="https://img.shields.io/badge/GitHub-anandkumarbero--git-181717?style=for-the-badge&logo=github"/>
  </a>
  <a href="https://www.linkedin.com/">
    <img src="https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin"/>
  </a>
</p>---

<p align="center">
  ⭐ If you find this project interesting, consider giving the repository a star!
</p><p align="center">
  <b>Built with Python, Machine Learning and curiosity. 🚀</b>
</p>
