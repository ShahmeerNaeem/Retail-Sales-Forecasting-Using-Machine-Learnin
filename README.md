# 🛒 Rossmann Store Sales Forecasting using Machine Learning

## Overview

Retail businesses rely on accurate sales forecasts to optimize inventory, improve staffing decisions, and plan promotional campaigns. Poor forecasting often leads to stock shortages, excess inventory, and revenue loss.

This project builds an end-to-end Machine Learning pipeline to forecast daily sales for Rossmann stores using historical sales data, store information, promotions, holidays, and engineered time-series features.

The project focuses on solving a real-world retail forecasting problem while demonstrating modern Data Science workflows, feature engineering techniques, model comparison, hyperparameter tuning, and model explainability.

---

## Business Problem

Retail chains need reliable sales predictions to:

- Reduce inventory waste
- Prevent stock shortages
- Improve supply chain planning
- Optimize promotional campaigns
- Increase operational efficiency

The objective is to predict future daily sales for each store using historical business data.

---

## Dataset

**Source**

Rossmann Store Sales Dataset (Kaggle)

The dataset contains historical daily sales records from over 1,100 Rossmann stores, including:

- Store information
- Daily sales
- Promotions
- Holidays
- Customer counts
- Competition information
- Store type
- Assortment type

---

## Project Workflow

### 1. Data Cleaning

- Merged store and sales datasets
- Removed closed stores
- Removed zero-sales records
- Handled missing values
- Converted dates into datetime format

---

### 2. Exploratory Data Analysis

Performed detailed analysis to understand sales behavior.

Visualizations include:

- Monthly sales trends
- Promotion impact
- Sales by weekday
- Sales distribution by store type
- Correlation heatmap

---

### 3. Feature Engineering

Created advanced features including:

- Year
- Month
- Quarter
- Week of Year
- Weekend indicator
- State holiday flag
- Competition duration
- 7-day sales lag
- 30-day sales lag
- Rolling averages
- Rolling median
- Rolling maximum
- Rolling minimum
- Days since previous promotion

Categorical variables were encoded using one-hot encoding.

---

### 4. Machine Learning Models

Models implemented:

- Linear Regression
- Random Forest Regressor
- XGBoost
- LightGBM

---

### 5. Hyperparameter Tuning

Optimized the best-performing model using:

- RandomizedSearchCV
- TimeSeriesSplit Cross Validation

---

### 6. Model Evaluation

Evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)
- R² Score

Additional evaluation:

- Actual vs Predicted visualization
- Residual analysis
- Error distribution

---

### 7. Explainable AI

Implemented SHAP (SHapley Additive Explanations) to identify the most influential features affecting sales predictions.

This improves model transparency and provides business-friendly explanations.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- LightGBM
- XGBoost
- SHAP
- Joblib

---

## Project Structure

```
Rossmann-Store-Sales-Forecasting
│
├── data
│
├── notebooks
│
├── models
│
├── images
│
├── README.md
│
├── requirements.txt
│
└── sales_forecasting.py
```

---

## Key Business Insights

- Promotions significantly increase store sales.
- Weekend sales differ from weekday sales.
- Historical sales are among the strongest predictors of future revenue.
- Competition distance influences store performance.
- Seasonal patterns have a measurable impact on sales.

---

## Future Improvements

- Deploy the model using Streamlit.
- Predict the next 30 days of sales.
- Integrate weather and economic indicators.
- Build an interactive forecasting dashboard.
- Deploy the model on Azure or AWS.

---

## Skills Demonstrated

- Data Cleaning
- Exploratory Data Analysis
- Feature Engineering
- Machine Learning
- Regression Modeling
- Hyperparameter Tuning
- Time Series Validation
- Explainable AI
- Business Analytics
- Model Deployment Preparation

---

## Author

**Shahmeer Naeem**

Bachelor's Student in Data Science

Passionate about Machine Learning, Predictive Analytics, and solving real-world business problems using Data Science.
