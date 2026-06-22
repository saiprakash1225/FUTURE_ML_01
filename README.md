# FUTURE_ML_01

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# ---------------------------------
# Sample Sales Data
# ---------------------------------
data = {
    "Date": pd.date_range(start="2024-01-01", periods=30),
    "Sales": [
        120,125,130,128,135,140,145,150,148,155,
        160,162,168,170,175,180,185,190,192,198,
        200,205,210,215,220,225,230,235,240,245
    ]
}

df = pd.DataFrame(data)

# ---------------------------------
# Feature Engineering
# ---------------------------------
df["Day"] = np.arange(len(df))

X = df[["Day"]]
y = df["Sales"]

# ---------------------------------
# Train Model
# ---------------------------------
model = LinearRegression()
model.fit(X, y)

# ---------------------------------
# Predict Existing Data
# ---------------------------------
predictions = model.predict(X)

# ---------------------------------
# Model Evaluation
# ---------------------------------
mae = mean_absolute_error(y, predictions)

print("Model Performance")
print("-----------------")
print("MAE:", round(mae, 2))

# ---------------------------------
# Forecast Next 7 Days
# ---------------------------------
future_days = 7

future_X = pd.DataFrame({
    "Day": np.arange(len(df), len(df) + future_days)
})

future_predictions = model.predict(future_X)

future_dates = pd.date_range(
    start=df["Date"].max() + pd.Timedelta(days=1),
    periods=future_days
)

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Forecasted_Sales": np.round(future_predictions, 2)
})

print("\nNext 7 Days Forecast")
print("--------------------")
print(forecast_df)

# ---------------------------------
# Visualization
# ---------------------------------
plt.figure(figsize=(10, 5))

plt.plot(
    df["Date"],
    df["Sales"],
    marker="o",
    label="Actual Sales"
)

plt.plot(
    df["Date"],
    predictions,
    color="red",
    label="Model Trend"
)

plt.plot(
    forecast_df["Date"],
    forecast_df["Forecasted_Sales"],
    marker="o",
    linestyle="--",
    color="green",
    label="Future Forecast"
)

plt.title("Sales & Demand Forecasting")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)

plt.show()