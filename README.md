# 🍔 FoodInTime – Food Delivery Time Prediction

FoodInTime is a Machine Learning web application that predicts estimated food delivery time based on order details, restaurant information, delivery distance, traffic conditions, weather, and rider details.

The application uses a **Tuned Random Forest Regressor** to generate delivery time predictions through an interactive Streamlit interface.

## 🚀 Project Overview

The objective of this project is to build an end-to-end Machine Learning solution that estimates food delivery time using multiple numerical and categorical features.

Users can enter delivery-related details and get an estimated delivery time instantly.

## ✨ Features

- Interactive and user-friendly Streamlit interface.
- Prediction based on 22 input features.
- Numerical and categorical input handling.
- Data preprocessing and feature engineering.
- Feature selection using SelectKBest.
- Model comparison and hyperparameter tuning.
- Tuned Random Forest Regressor for prediction.
- Real-time prediction based on user inputs.

## 📊 Dataset Information

- **Dataset:** Food Delivery Time Prediction
- **Records:** 50,000
- **Columns:** 24
- **Input Features:** 23
- **Target Variable:** `Time_taken_min`

The dataset contains information about:

- Order details
- Restaurant ratings and preparation time
- Rider experience and ratings
- Road distance and traffic conditions
- Weather and vehicle type
- Delivery priority and location zones

*Note: The dataset used in this project is synthetic.*

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## ⚙️ Machine Learning Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Train-Test Split
6. Categorical Encoding using OneHotEncoder
7. Feature Selection using SelectKBest
8. Feature Scaling using StandardScaler
9. Model Training and Comparison
10. Hyperparameter Tuning using GridSearchCV
11. Model Evaluation
12. Model Deployment using Streamlit

## 🤖 Model Performance

**Best Model: Tuned Random Forest Regressor**

| Evaluation Metric | Test Result |
|---|---:|
| R² Score | 0.9914 |
| MAE | 2.56 minutes |
| MSE | 10.90 |
| RMSE | 3.30 minutes |

The Tuned Random Forest Regressor achieved the best performance among the evaluated models on the test dataset.

## 📁 Project Structure

```text
FoodInTime/
│
├── app.py
├── best_rf_model.pkl
├── scaler.pkl
├── selector.pkl
├── encoder.pkl
├── feature_columns.pkl
├── num_cols.pkl
├── cat_cols.pkl
│
├── requirements.txt
└── README.md
```

## 💻 Installation and Setup

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Navigate to the project directory**

```bash
cd FoodInTime
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

**5. Open the application**

Streamlit will provide a local URL in your terminal. Open it in your browser to use FoodInTime.

## 📸 Application Preview

Add your Streamlit application screenshots here.

```markdown
![FoodInTime Application](screenshots/FoodInTime.jpeg)
![FoodInTime Prediction](screenshots/prediction.jpeg)
```

## 🎯 Project Outcome

Developed an end-to-end Machine Learning application that combines data analysis, preprocessing, feature selection, model optimization, and deployment into an interactive food delivery time prediction system.

## 👩‍💻 Author

**Vaishnavi Sainath Pachange**

- GitHub: [Vaishu15764](https://github.com/Vaishu15764)
- LinkedIn: [Vaishnavi Pachange](https://www.linkedin.com/in/vaishnavi-pachange-622775235/)

---

⭐ If you find this project interesting, consider giving it a star!
