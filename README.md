# Food Delivery Time Prediction

## Project Overview

This project uses Machine Learning to predict the time required to deliver food orders.

The objective is to build a regression model that estimates delivery time in minutes using information available when an order is placed. Accurate predictions can help improve delivery estimates, customer experience, and delivery operations.

## Problem Statement

Given order details such as restaurant information, order size, delivery distance, weather conditions, and courier information, predict the total delivery time.

**Target variable:** `delivery_minutes`

This is a supervised Machine Learning regression problem.

## Dataset

The project uses two datasets:

- `deliveries_train.csv` – Training dataset containing order features and actual delivery times.
- `deliveries_test.csv` – Test dataset containing order features without the target variable.

### Features

| Feature | Description |
|---|---|
| `order_id` | Unique order identifier |
| `order_placed_at` | Date and time when the order was placed |
| `restaurant_id` | Restaurant identifier |
| `cuisine` | Type of cuisine |
| `restaurant_avg_prep_minutes` | Average restaurant preparation time |
| `city_zone` | Delivery area or city zone |
| `distance_km` | Distance to the delivery destination |
| `items_count` | Number of items in the order |
| `order_subtotal` | Total order value |
| `courier_vehicle` | Courier's vehicle type |
| `courier_trips_completed` | Number of trips completed by the courier |
| `weather` | Weather conditions |

**Target:** `delivery_minutes`

## Project Workflow

1. **Data Loading** – Load the training and test datasets using Pandas.
2. **Exploratory Data Analysis (EDA)** – Analyze distributions, missing values, outliers, and relationships between variables.
3. **Data Preprocessing** – Handle missing values and prepare numerical and categorical features.
4. **Feature Engineering** – Prepare useful features from order information and timestamps.
5. **Model Training** – Train regression models using the training dataset.
6. **Model Evaluation** – Evaluate model performance using MAE, RMSE, and R² score.
7. **Model Comparison** – Compare different models against a baseline model.
8. **Feature Importance** – Identify which variables contribute most to delivery-time predictions.
9. **Final Prediction** – Generate delivery-time predictions for the test dataset.

## Machine Learning Models

The project explores and compares the following regression models:

- **CatBoost Regressor** – A gradient boosting algorithm that handles categorical features effectively.
- **Gradient Boosting Regressor** – An ensemble learning method that combines multiple decision trees.
- **Baseline Model** – Uses the average delivery time as a reference for evaluating model performance.

## Evaluation Metrics

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted delivery times.
- **RMSE (Root Mean Squared Error):** Penalizes larger prediction errors more heavily.
- **R² Score:** Measures how much variation in delivery time is explained by the model.

The main evaluation metric is MAE because it is easy to interpret in minutes.

## Results

Actual validation results should be added after running the notebook.

| Model | Validation MAE |
|---|---:|
| Average Baseline | To be calculated |
| CatBoost Regressor | To be calculated |
| Gradient Boosting Regressor | To be calculated |

The goal is to achieve at least a **30% reduction in MAE compared with the average baseline**.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- CatBoost
- Jupyter Notebook

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/devasyaprajapati2301-stack/Delivery-Time-Prediction.git
```

### 2. Navigate to the project folder

```bash
cd Delivery-Time-Prediction
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn catboost jupyter
```

### 4. Add the datasets

Place these files in the project directory:

- `deliveries_train.csv`
- `deliveries_test.csv`

### 5. Run the Jupyter Notebook

```bash
jupyter notebook
```

Open `Delivery_Time_Prediction.ipynb` and run all cells.

## Expected Prediction Output

The final predictions file should be named `predictions.csv`.

It must contain exactly two columns:

| Column | Description |
|---|---|
| `order_id` | Unique order identifier |
| `predicted_minutes` | Predicted delivery time in minutes |

The file should contain one prediction for every row in the test dataset.

## Key Learnings

- Exploratory data analysis and data visualization.
- Handling missing values and extreme observations.
- Preparing numerical and categorical variables.
- Training and comparing regression models.
- Evaluating model performance using MAE, RMSE, and R².
- Understanding feature importance.
- Generating predictions for unseen data.

## Future Improvements

- Experiment with additional models such as XGBoost and LightGBM.
- Perform hyperparameter tuning.
- Improve timestamp-based feature engineering.
- Explore cross-validation strategies.
- Analyze large prediction errors and improve model accuracy.

## Author

**Devasya Prajapati**

GitHub: [devasyaprajapati2301-stack](https://github.com/devasyaprajapati2301-stack)

---

*An end-to-end Machine Learning project focused on food delivery time prediction.*
