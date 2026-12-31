# Food Delivery Time Prediction

**Machine Learning: Business Analysis and Model Development**

| | |
|---|---|
| **Domain** | Food Delivery & Logistics |
| **Tools** | Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, CatBoost |
| **Final model** | CatBoost Regressor |
| **Validation MAE** | 3.08 minutes (59.7% lower than the baseline) |

## 1. Executive Summary

This project predicts food delivery time in minutes from order, restaurant, courier and weather information. It covers data exploration, preprocessing, feature engineering, model comparison and error analysis.

Three approaches were compared: an average baseline, Gradient Boosting and CatBoost. CatBoost performed best, with a validation Mean Absolute Error (MAE) of **3.08 minutes**, against **7.63 minutes** for the baseline.

## 2. Business Problem

Food delivery platforms need reliable time estimates to improve customer experience and operational planning. Inaccurate estimates cause dissatisfaction and make deliveries harder to manage.

**Business question:** Can machine learning predict delivery times more accurately than a simple average?

## 3. Dataset Overview

| File | Records | Contents |
|---|---:|---|
| `deliveries_train.csv` | 8,000 | Order features and actual delivery time |
| `deliveries_test.csv` | 2,000 | Order features only |

| Feature | Description |
|---|---|
| `order_id` | Unique order identifier |
| `order_placed_at` | Date and time of the order |
| `restaurant_id` | Restaurant identifier |
| `cuisine` | Type of cuisine |
| `restaurant_avg_prep_minutes` | Average restaurant preparation time |
| `city_zone` | Delivery area |
| `distance_km` | Delivery distance |
| `items_count` | Number of items ordered |
| `order_subtotal` | Order value |
| `courier_vehicle` | Courier's vehicle type |
| `courier_trips_completed` | Trips completed by the courier |
| `weather` | Weather condition |
| `delivery_minutes` | **Target** (training data only) |

## 4. Data Cleaning and Exploratory Analysis

- The training data has missing values in `courier_trips_completed` (329) and `weather` (228).
- Missing weather values were labelled `Unknown`.
- Delivery times range from 8 to 139 minutes, with a mean of 32 and a median of 31.
- Most orders take 20 to 40 minutes, with a long tail of slow deliveries.
- 88 orders took more than 60 minutes and 37 took more than 90. These were kept because they may be genuine delays.

## 5. Feature Engineering

| Feature | Description |
|---|---|
| `order_hour` | Hour the order was placed |
| `order_day` | Day of the week |
| `order_month` | Month of the order |
| `is_weekend` | Saturday or Sunday |
| `is_rush_hour` | Order hour is 12, 13, 19 or 20 |
| `log_trips` | Log-scaled courier trip count |
| `prep_plus_distance` | Preparation time + 3 × distance in km |

`restaurant_id` is treated as a category, not a number.

## 6. Preprocessing and Validation

- **CatBoost:** handles categorical columns and missing numerical values directly.
- **Gradient Boosting:** uses a Scikit-learn pipeline with median imputation, most-frequent imputation and one-hot encoding.
- **Split:** random 80/20 split (6,400 training and 1,600 validation orders, `random_state=42`).

## 7. Models

| Model | Key settings |
|---|---|
| Average baseline | Predicts the mean training delivery time |
| Gradient Boosting | 300 trees, learning rate 0.05, max depth 8 |
| CatBoost | Up to 1,000 iterations, learning rate 0.05, depth 6, MAE loss, early stopping |

## 8. Results

| Model | MAE (min) | RMSE (min) |
|---|---:|---:|
| Average baseline | 7.63 | 10.61 |
| Gradient Boosting | 3.56 | 7.06 |
| **CatBoost** | **3.08** | **6.57** |

CatBoost's R² score is **0.616**, meaning it explains about 62% of the variation in validation delivery times.

## 9. Feature Importance

| Feature | CatBoost importance |
|---|---:|
| `prep_plus_distance` | 42.93 |
| `courier_vehicle` | 11.33 |
| `weather` | 6.85 |
| `order_hour` | 6.54 |
| `restaurant_avg_prep_minutes` | 5.48 |
| `distance_km` | 5.47 |

Preparation time and distance matter most. Feature importance shows predictive contribution, not direct cause.

## 10. Error Analysis

- The 10 worst predictions account for **73.9%** of the total squared error.
- The largest miss was an order that took 137 minutes but was predicted at about 32.
- These orders share no single clear weather, vehicle, zone or hour. Factors missing from the data, such as courier problems or reassignment, may explain them.

## 11. Test Predictions

The CatBoost model trained on the 80% training split generates predictions for all 2,000 test orders. Running the notebook saves them to `predictions.csv`.

| Column | Description |
|---|---|
| `order_id` | Unique order identifier |
| `predicted_delivery_minutes` | Estimated delivery time, rounded to 1 decimal |

## 12. Business Recommendations

1. Improve restaurant preparation time estimates.
2. Factor delivery distance into arrival estimates.
3. Monitor delivery performance by order hour.
4. Collect more operational data to explain unusual delays.
5. Retrain the model as new delivery records arrive.

## 13. Limitations and Future Improvements

- Confirm that courier and weather data are available when an order is placed.
- Validate on a time-based split to better simulate future orders.
- Use a separate test split, since early stopping used the validation set and the CatBoost score may be slightly optimistic.
- Retrain the final model on all 8,000 records before predicting.
- Tune hyperparameters and try XGBoost or LightGBM.
- Add traffic and road-condition data.

## 14. How to Run

```bash
git clone https://github.com/devasyaprajapati2301-stack/Delivery-Time-Prediction.git
cd Delivery-Time-Prediction
pip install pandas numpy matplotlib seaborn scikit-learn catboost jupyter
jupyter notebook
```

Open `Delivery_Time_Prediction.ipynb` and run the cells. The notebook was written in Google Colab, so when running locally, remove the two `google.colab` lines that upload the files.

## Author

**Devasya Prajapati**
GitHub: [devasyaprajapati2301-stack](https://github.com/devasyaprajapati2301-stack)
