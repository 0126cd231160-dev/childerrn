
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt

# -------------------------------
# Step 1: Generate Dataset
# -------------------------------

data = []

start_date = datetime(2023, 1, 1)
cbp_custody = 500
hhs_care = 700

for i in range(200):
    date = start_date + timedelta(days=i)

    intake = 120 + (i % 50)
    transfers = int(intake * 0.7)
    discharges = int(hhs_care * 0.08)

    # Logical constraints
    transfers = min(transfers, cbp_custody)
    discharges = min(discharges, hhs_care)

    # Update system
    cbp_custody = max(0, cbp_custody + intake - transfers)
    hhs_care = max(0, hhs_care + transfers - discharges)

    data.append([
        date,
        intake,
        cbp_custody,
        transfers,
        hhs_care,
        discharges
    ])

columns = [
    "Date",
    "Children apprehended and placed in CBP custody",
    "Children in CBP custody",
    "Children transferred out of CBP custody",
    "Children in HHS Care",
    "Children discharged from HHS Care"
]

df = pd.DataFrame(data, columns=columns)

# -------------------------------
# Step 2: Time-Series Preparation
# -------------------------------

df["Date"] = pd.to_datetime(df["Date"])
df.set_index("Date", inplace=True)

# Ensure daily frequency (IMPORTANT)
df = df.asfreq("D")

# -------------------------------
# Step 3: KPI Features
# -------------------------------

df["Total System Load"] = df["Children in CBP custody"] + df["Children in HHS Care"]

df["Net Intake"] = (
    df["Children transferred out of CBP custody"] -
    df["Children discharged from HHS Care"]
)

df["Growth Rate"] = df["Total System Load"].pct_change()

df["7 Day Avg"] = df["Total System Load"].rolling(7).mean()

# Fill any missing values (safety)
df.fillna(method="bfill", inplace=True)

# Save dataset
df.to_excel("system_capacity_dataset_with_kpi.xlsx")

print("✅ Dataset created successfully!")

# -------------------------------
# Step 4: ARIMA Forecasting
# -------------------------------

ts = df["Total System Load"]

# Fit ARIMA model
model = ARIMA(ts, order=(2, 1, 2))
model_fit = model.fit()

# Forecast next 30 days
forecast_steps = 30
forecast = model_fit.forecast(steps=forecast_steps)

# Future dates
future_dates = pd.date_range(
    start=ts.index[-1] + timedelta(days=1),
    periods=forecast_steps,
    freq="D"
)

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Forecasted Load": forecast
})

forecast_df.set_index("Date", inplace=True)

# Save forecast
forecast_df.to_excel("forecast_output.xlsx")

print("\n📈 Forecast (Next 30 Days):")
print(forecast_df)

# -------------------------------
# Step 5: Plot (Very Useful)
# -------------------------------

plt.figure(figsize=(10, 5))

plt.plot(df["Total System Load"], label="Actual")
plt.plot(forecast_df["Forecasted Load"], label="Forecast", linestyle="--")

plt.title("System Load Forecast")
plt.xlabel("Date")
plt.ylabel("Load")
plt.legend()

plt.show()
# -------------------------------
# Step 6: Advanced Visualizations
# -------------------------------

import matplotlib.pyplot as plt

# 1. Total System Load + Rolling Average
plt.figure(figsize=(12,6))
plt.plot(df["Total System Load"], label="Total System Load")
plt.plot(df["7 Day Avg"], label="7-Day Avg", linestyle="--")
plt.title("Total System Load Trend")
plt.xlabel("Date")
plt.ylabel("Children Count")
plt.legend()
plt.grid()
plt.show()


# 2. Inflow vs Outflow (Bar Chart)
plt.figure(figsize=(12,6))
plt.bar(df.index, df["Children transferred out of CBP custody"], label="Transfers (Inflow)")
plt.bar(df.index, df["Children discharged from HHS Care"], label="Discharges (Outflow)", alpha=0.7)
plt.title("Inflow vs Outflow")
plt.xlabel("Date")
plt.ylabel("Children Count")
plt.legend()
plt.xticks(rotation=45)
plt.show()


# 3. Net Intake Trend (Area Chart)
plt.figure(figsize=(12,6))
plt.fill_between(df.index, df["Net Intake"], alpha=0.5)
plt.axhline(0)
plt.title("Net Intake Pressure (Positive = Stress)")
plt.xlabel("Date")
plt.ylabel("Net Intake")
plt.show()


# 4. CBP vs HHS Load Comparison
plt.figure(figsize=(12,6))
plt.plot(df["Children in CBP custody"], label="CBP Custody")
plt.plot(df["Children in HHS Care"], label="HHS Care")
plt.title("CBP vs HHS Load Comparison")
plt.xlabel("Date")
plt.ylabel("Children Count")
plt.legend()
plt.show()


# 5. Growth Rate Trend
plt.figure(figsize=(12,6))
plt.plot(df["Growth Rate"])
plt.axhline(0)
plt.title("Care Load Growth Rate")
plt.xlabel("Date")
plt.ylabel("Growth Rate")
plt.show()


# 6. Forecast Visualization (Enhanced)
plt.figure(figsize=(12,6))
plt.plot(df["Total System Load"], label="Actual Data")
plt.plot(forecast_df["Forecasted Load"], linestyle="--", label="Forecast")
plt.title("Actual vs Forecasted System Load")
plt.xlabel("Date")
plt.ylabel("Load")
plt.legend()
plt.grid()
plt.show()
# -------------------------------
# Step 7: KPI Summary Report
# -------------------------------

print("\n📊 KPI SUMMARY REPORT\n")

print("Total Children Under Care (Latest):", df["Total System Load"].iloc[-1])

print("Average Net Intake:", df["Net Intake"].mean())

print("Max System Load:", df["Total System Load"].max())

print("Min System Load:", df["Total System Load"].min())

print("Volatility (Std Dev):", df["Total System Load"].std())

# Backlog Indicator
backlog_days = (df["Net Intake"] > 0).sum()
print("Backlog Days (Pressure Days):", backlog_days)