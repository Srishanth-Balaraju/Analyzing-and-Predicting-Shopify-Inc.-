# ============================================================
# UPDATED DATA SCIENCE PROJECT ON shopify_data.csv
# ✔ Simple Linear Regression only
# ✔ No Logistic Regression
# ✔ No Multiple Linear Regression
# ✔ Violin Chart Removed
# ✔ Pie Chart Added
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore, shapiro, norm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -------------------------------
# 1. LOAD DATASET
# -------------------------------
df = pd.read_csv("shopify_data.csv")

# Remove duplicate header row if exists
df = df[df["date"] != "date"]

# Convert data types
df["date"] = pd.to_datetime(df["date"], errors="coerce")

cols = ["open", "high", "low", "close", "adj_close", "volume"]
for col in cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("Dataset Shape:", df.shape)
print(df.head())

# -------------------------------
# 2. EDA
# -------------------------------
print("\nMissing Values:\n", df.isnull().sum())

# Fill missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

print("\nSummary Statistics:\n")
print(df.describe())

print("\nCorrelation:\n")
print(df.corr(numeric_only=True))

# -------------------------------
# 3. OUTLIER DETECTION
# -------------------------------
z_scores = np.abs(zscore(df[cols]))
print("\nOutliers Count:")
print((z_scores > 3).sum())

# -------------------------------
# 4. VISUALIZATION (9 GRAPHS)
# -------------------------------
sns.set(style="whitegrid")

# 1 Line Chart
plt.figure(figsize=(8,5))
plt.plot(df["date"], df["close"])
plt.title("1. Closing Price Over Time")
plt.show()

# 2 Histogram
plt.figure(figsize=(8,5))
sns.histplot(df["close"], kde=True)
plt.title("2. Distribution of Close Price")
plt.show()

# 3 Boxplot
plt.figure(figsize=(8,5))
sns.boxplot(x=df["close"])
plt.title("3. Boxplot of Close Price")
plt.show()

# 4 Scatter
plt.figure(figsize=(8,5))
sns.scatterplot(x=df["open"], y=df["close"])
plt.title("4. Open vs Close")
plt.show()

# 5 Scatter
plt.figure(figsize=(8,5))
sns.scatterplot(x=df["high"], y=df["low"])
plt.title("5. High vs Low")
plt.show()

# 6 Heatmap
plt.figure(figsize=(8,5))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("6. Correlation Heatmap")
plt.show()

# 7 Volume Trend
plt.figure(figsize=(8,5))
plt.plot(df["date"], df["volume"])
plt.title("7. Volume Trend")
plt.show()

# 8 Bar Chart
plt.figure(figsize=(8,5))
plt.bar(df.index[:20], df["close"][:20])
plt.title("8. First 20 Close Prices")
plt.show()

# 9 Pie Chart
labels = ["Open Mean", "Close Mean", "High Mean", "Low Mean"]
values = [
    df["open"].mean(),
    df["close"].mean(),
    df["high"].mean(),
    df["low"].mean()
]

plt.figure(figsize=(7,7))
plt.pie(values, labels=labels, autopct='%1.1f%%', startangle=90)
plt.title("9. Mean Price Distribution")
plt.show()

# -------------------------------
# 5. Z-TEST (Manual)
# -------------------------------
def ztest_manual(sample, value):
    n = len(sample)
    mean = np.mean(sample)
    std = np.std(sample, ddof=1)
    z = (mean - value) / (std / np.sqrt(n))
    p = 2 * (1 - norm.cdf(abs(z)))
    return z, p

z_stat, p_val = ztest_manual(df["close"], 50)

print("\nZ-Test Result")
print("Z-Statistic:", z_stat)
print("P-Value:", p_val)

# -------------------------------
# 6. SHAPIRO TEST
# -------------------------------
sample_data = df["close"].dropna().sample(min(500, len(df)))
stat, p = shapiro(sample_data)

print("\nShapiro-Wilk Test")
print("Statistic:", stat)
print("P-value:", p)

# -------------------------------
# 7. SIMPLE LINEAR REGRESSION
# Predict Close using Open only
# -------------------------------
X = df[["open"]]   # one independent variable only
y = df["close"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nSimple Linear Regression")
print("Coefficient:", model.coef_[0])
print("Intercept:", model.intercept_)
print("R2 Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# Regression Line Plot
plt.figure(figsize=(8,5))
plt.scatter(X_test, y_test, label="Actual Data")
plt.plot(X_test, y_pred, color="red", linewidth=2, label="Regression Line")
plt.title("Simple Linear Regression")
plt.xlabel("Open Price")
plt.ylabel("Close Price")
plt.legend()
plt.show()

print("\nProject Completed Successfully!")
