"""
Product Demand Forecasting using Time Series Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# ─────────────────────────────────────────────
# 1. CREATE DATASET
# ─────────────────────────────────────────────
np.random.seed(42)
dates = pd.date_range(start="2022-01-01", periods=730, freq="D")

trend      = np.linspace(10, 50, 730)
seasonality= 10 * np.sin(2 * np.pi * np.arange(730) / 365)
noise      = np.random.normal(0, 3, 730)
sales      = (trend + seasonality + noise).round(0).astype(int)
sales      = np.clip(sales, 1, 100)

df = pd.DataFrame({"Date": dates, "Sales": sales})
df.to_csv("product_sales_data.csv", index=False)
print("Dataset created and saved as 'product_sales_data.csv'")

# ─────────────────────────────────────────────
# 2. LOAD & CLEAN
# ─────────────────────────────────────────────
df = pd.read_csv("product_sales_data.csv", parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)
df["Sales"] = df["Sales"].interpolate()
print("Data Cleaning Complete.")
print(df[["Date","Sales"]].head())

# ─────────────────────────────────────────────
# 3. MOVING AVERAGES
# ─────────────────────────────────────────────
df["MA_7"]  = df["Sales"].rolling(window=7,  min_periods=1).mean()
df["MA_30"] = df["Sales"].rolling(window=30, min_periods=1).mean()

# ─────────────────────────────────────────────
# 4. LINEAR REGRESSION FORECAST
# ─────────────────────────────────────────────
df["day_index"] = np.arange(len(df))
X = df[["day_index"]].values
y = df["Sales"].values

model = LinearRegression()
model.fit(X, y)

last_idx     = df["day_index"].max()
future_idx   = np.arange(last_idx + 1, last_idx + 31).reshape(-1, 1)
future_dates = pd.date_range(start=df["Date"].max() + pd.Timedelta(days=1), periods=30)
future_pred  = model.predict(future_idx)

forecast_df = pd.DataFrame({
    "Date":             future_dates,
    "Predicted_Demand": future_pred.round(6)
})
print("\nAnalysis Complete.")
print("--- 30 Day Demand Forecast ---")
print(forecast_df[["Date","Predicted_Demand"]].head())

forecast_df.to_csv("demand_forecast_30days.csv", index=False)

# ─────────────────────────────────────────────
# 5. GRAPH 1 — Seasonal Decomposition (manual)
# ─────────────────────────────────────────────
period = 365
observed = df["Sales"].values
dates_idx = df["Date"]

# Trend: centered moving average
trend_vals = pd.Series(observed).rolling(window=period, center=True, min_periods=1).mean().values

# Seasonal: average deviation from trend per day-of-year
detrended = observed - trend_vals
df["doy"] = df["Date"].dt.dayofyear
seasonal_avg = df.groupby("doy")["Sales"].transform(
    lambda x: x.mean()) - df["Sales"].mean()
seasonal_vals = seasonal_avg.values

# Residual
resid_vals = observed - trend_vals - seasonal_vals

fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
fig.suptitle("Sales", fontsize=13)

axes[0].plot(dates_idx, observed,      color="steelblue", lw=0.8)
axes[0].set_ylabel("Sales");           axes[0].grid(True, alpha=0.3)

axes[1].plot(dates_idx, trend_vals,    color="steelblue", lw=0.8)
axes[1].set_ylabel("Trend");           axes[1].grid(True, alpha=0.3)

axes[2].plot(dates_idx, seasonal_vals, color="steelblue", lw=0.8)
axes[2].set_ylabel("Seasonal");        axes[2].grid(True, alpha=0.3)

axes[3].plot(dates_idx, resid_vals,    color="steelblue", lw=0.8)
axes[3].set_ylabel("Resid");           axes[3].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("graph1_decomposition.png", dpi=120, bbox_inches="tight")
plt.show()
print("Graph 1 saved.")

# ─────────────────────────────────────────────
# 6. GRAPH 2 — 30-Day Future Demand Forecast
# ─────────────────────────────────────────────
recent_sales = df.tail(90)

plt.figure(figsize=(14,6))

# Background style
plt.style.use('seaborn-v0_8-darkgrid')

# Actual noisy data (light)
plt.plot(df["Date"], df["Sales"],
         color="#AAB7B8", linewidth=1, alpha=0.6,
         label="Actual Daily Sales")

# 7-day MA (smooth)
plt.plot(df["Date"], df["MA_7"],
         color="#1F77B4", linewidth=2.5,
         label="7-Day Moving Average")

# 30-day MA (main trend highlight)
plt.plot(df["Date"], df["MA_30"],
         color="#E74C3C", linewidth=3,
         label="30-Day Trend")

# Fill area under trend (premium look)
plt.fill_between(df["Date"], df["MA_30"],
                 color="#E74C3C", alpha=0.1)

# Titles and labels
plt.title("Product Demand Analysis with Trend Smoothing",
          fontsize=14, fontweight='bold')

plt.xlabel("Date", fontsize=11)
plt.ylabel("Units Sold", fontsize=11)

# Legend styling
plt.legend(frameon=True, shadow=True)

# Remove top/right borders (clean look)
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)

plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────
# 7. GRAPH 3 — Actual Sales vs Moving Averages
# ─────────────────────────────────────────────
plt.figure(figsize=(12, 5))
plt.plot(df["Date"], df["Sales"],
         color="steelblue", lw=0.6, alpha=0.6, label="Actual Daily Sales")
plt.plot(df["Date"], df["MA_7"],
         color="blue", lw=1.4, label="7-Day Moving Average")
plt.plot(df["Date"], df["MA_30"],
         color="red", lw=1.8, label="30-Day Moving Average (Trend)")
plt.title("Product Demand: Actual Sales vs Moving Averages")
plt.xlabel("Date")
plt.ylabel("Units Sold")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("graph3_moving_averages.png", dpi=120, bbox_inches="tight")
plt.show()
print("Graph 3 saved.")

print("\nDone! Files saved: product_sales_data.csv, demand_forecast_30days.csv")
print("Graphs: graph1_decomposition.png, graph2_forecast.png, graph3_moving_averages.png")