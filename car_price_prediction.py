"""
Task 3: Car Price Prediction with Machine Learning
====================================================
Predicts used car selling prices using regression models.
Dataset: Car Price Prediction (Kaggle)
  https://www.kaggle.com/datasets/vijayaadithyanvg/car-price-predictionused-cars

Place the dataset file as 'car_data.csv' in the same directory.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ── 1. Load Dataset ─────────────────────────────────────────────────────────────

try:
    df = pd.read_csv("car_data.csv")
    print(f"Dataset loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")
except FileNotFoundError:
    print("car_data.csv not found — generating synthetic dataset for demo...")
    np.random.seed(42)
    n = 8128
    brands  = ["Maruti","Hyundai","Honda","Toyota","Ford","BMW","Audi","Mercedes","Volkswagen","Kia"]
    fuels   = ["Petrol","Diesel","CNG","Electric"]
    sellers = ["Individual","Dealer","Trustmark Dealer"]
    owners  = ["First Owner","Second Owner","Third Owner","Fourth & Above Owner"]
    trans   = ["Manual","Automatic"]

    years   = np.random.randint(2000, 2024, n)
    km      = np.random.exponential(50000, n).clip(100, 350000).astype(int)
    engine  = np.random.choice([800,1000,1200,1500,1600,1800,2000,2500,3000], n)
    power   = engine * np.random.uniform(0.05, 0.15, n)
    seats   = np.random.choice([2,4,5,6,7,8], n, p=[0.02,0.05,0.68,0.05,0.12,0.05,0.03])
    mileage = np.random.uniform(8, 30, n)
    fuel_c  = np.random.choice(fuels,   n, p=[0.52,0.38,0.07,0.03])
    sel_c   = np.random.choice(sellers, n, p=[0.60,0.30,0.10])
    own_c   = np.random.choice(owners,  n, p=[0.60,0.25,0.10,0.05])
    tr_c    = np.random.choice(trans,   n, p=[0.70,0.30])
    brand   = np.random.choice(brands,  n)

    base_price = (
        3000 +
        (years - 2000) * 800 -
        km * 0.025 +
        power * 65 +
        (engine - 800) * 2 +
        (fuel_c == "Diesel") * 2500 +
        (fuel_c == "Electric") * 8000 +
        (tr_c == "Automatic") * 1800 +
        (brand == "BMW") * 15000 +
        (brand == "Mercedes") * 18000 +
        (brand == "Audi") * 12000
    )
    selling_price = (base_price * np.random.uniform(0.85, 1.15, n)).clip(500).astype(int)

    df = pd.DataFrame({
        "name": brand, "year": years, "selling_price": selling_price,
        "km_driven": km, "fuel": fuel_c, "seller_type": sel_c,
        "transmission": tr_c, "owner": own_c,
        "mileage": mileage, "engine": engine, "max_power": power.round(1), "seats": seats
    })
    print(f"Synthetic dataset created: {df.shape}")

# ── 2. EDA ──────────────────────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("   EXPLORATORY DATA ANALYSIS")
print("=" * 55)
print(df[["selling_price","km_driven","engine","max_power","year"]].describe().round(0))
print("\nFuel type distribution:\n", df["fuel"].value_counts())

# ── 3. Preprocessing ────────────────────────────────────────────────────────────

df.dropna(subset=["selling_price","km_driven","engine","max_power"], inplace=True)

for col in ["mileage","engine","max_power"]:
    if df[col].dtype == object:
        df[col] = df[col].str.extract(r"([\d.]+)").astype(float)

df["car_age"]     = 2024 - df["year"]
df["km_per_year"] = df["km_driven"] / df["car_age"].replace(0, 1)
df["power_to_wt"] = df["max_power"] / df["engine"]

cat_cols = ["fuel","seller_type","transmission","owner"]
le = LabelEncoder()
for col in cat_cols:
    df[col + "_enc"] = le.fit_transform(df[col].astype(str))

features = [
    "year","car_age","km_driven","km_per_year","engine","max_power",
    "power_to_wt","mileage","seats",
    "fuel_enc","seller_type_enc","transmission_enc","owner_enc"
]
target = "selling_price"

X = df[features].fillna(df[features].median())
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler   = StandardScaler()
X_tr_sc  = scaler.fit_transform(X_train)
X_te_sc  = scaler.transform(X_test)

# ── 4. Train & Evaluate Models ──────────────────────────────────────────────────

models_cfg = {
    "Linear Regression":   (LinearRegression(),           X_tr_sc,  X_te_sc),
    "Ridge Regression":    (Ridge(alpha=10),               X_tr_sc,  X_te_sc),
    "Decision Tree":       (DecisionTreeRegressor(max_depth=8, random_state=42), X_train, X_test),
    "KNN":                 (KNeighborsRegressor(n_neighbors=7), X_tr_sc, X_te_sc),
    "Random Forest":       (RandomForestRegressor(n_estimators=100, random_state=42), X_train, X_test),
    "Gradient Boosting":   (GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42), X_train, X_test),
}

results = {}
print("\n" + "=" * 55)
print("   MODEL COMPARISON")
print("=" * 55)
print(f"{'Model':<22} {'R2':>8} {'MAE':>10} {'RMSE':>10}")
print("-" * 52)

for name, (model, Xtr, Xte) in models_cfg.items():
    model.fit(Xtr, y_train)
    preds = model.predict(Xte)
    r2   = r2_score(y_test, preds)
    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    results[name] = {"model": model, "preds": preds, "r2": r2, "mae": mae, "rmse": rmse}
    print(f"{name:<22} {r2:>8.4f} {mae:>10,.0f} {rmse:>10,.0f}")

best_name = max(results, key=lambda k: results[k]["r2"])
best      = results[best_name]
print(f"\nBest model: {best_name}  (R2 = {best['r2']:.4f})")

# ── 5. Feature Importance ───────────────────────────────────────────────────────

gb_model    = results["Gradient Boosting"]["model"]
importances = pd.Series(gb_model.feature_importances_, index=features).sort_values(ascending=False)
print("\nFeature importances (Gradient Boosting):")
print(importances.round(4))

# ── 6. Cross-Validation ─────────────────────────────────────────────────────────

kf    = KFold(n_splits=5, shuffle=True, random_state=42)
cv_gb = cross_val_score(GradientBoostingRegressor(n_estimators=100, random_state=42),
                        X_train, y_train, cv=kf, scoring="r2")
cv_rf = cross_val_score(RandomForestRegressor(n_estimators=100, random_state=42),
                        X_train, y_train, cv=kf, scoring="r2")
print(f"\n5-fold CV R2  Gradient Boosting: {cv_gb.mean():.4f} +/- {cv_gb.std():.4f}")
print(f"5-fold CV R2  Random Forest    : {cv_rf.mean():.4f} +/- {cv_rf.std():.4f}")

# ── 7. Visualisation ─────────────────────────────────────────────────────────────

sns.set_style("whitegrid")
plt.rcParams.update({"font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False})

BLUE   = "#378add"
GREEN  = "#1d9e75"
PURPLE = "#7f77dd"
CORAL  = "#d85a30"

fig = plt.figure(figsize=(16, 16))
fig.suptitle("Car Price Prediction - ML Analysis Dashboard",
             fontsize=15, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.38)

# Plot 1: Actual vs Predicted
ax1 = fig.add_subplot(gs[0, :2])
sample = np.random.choice(len(y_test), min(400, len(y_test)), replace=False)
ax1.scatter(y_test.values[sample], best["preds"][sample],
            alpha=0.4, color=BLUE, edgecolors="none", s=20)
lims = [min(y_test.min(), best["preds"].min()), max(y_test.max(), best["preds"].max())]
ax1.plot(lims, lims, color=CORAL, linewidth=1.5, linestyle="--", label="Perfect fit")
ax1.set_title(f"Actual vs Predicted  ({best_name})", fontsize=11)
ax1.set_xlabel("Actual price ($)"); ax1.set_ylabel("Predicted price ($)")
ax1.legend(fontsize=9)
fmt = plt.FuncFormatter(lambda v, _: f"${v/1000:.0f}k")
ax1.xaxis.set_major_formatter(fmt); ax1.yaxis.set_major_formatter(fmt)

# Plot 2: Model R2 bar
ax2 = fig.add_subplot(gs[0, 2])
sorted_r2 = sorted(results.items(), key=lambda x: x[1]["r2"])
short = [n.split()[0] if "Gradient" not in n else "Grad.Boost" for n, _ in sorted_r2]
bcolors = [BLUE if v["r2"] == max(r["r2"] for r in results.values()) else "#b4b2a9"
           for _, v in sorted_r2]
ax2.barh(short, [v["r2"] for _, v in sorted_r2], color=bcolors, edgecolor="none")
ax2.set_title("Model R2 scores", fontsize=11); ax2.set_xlabel("R2"); ax2.set_xlim(0, 1.08)
for i, (_, v) in enumerate(sorted_r2):
    ax2.text(v["r2"] + 0.01, i, f"{v['r2']:.3f}", va="center", fontsize=9)

# Plot 3: Feature importance
ax3 = fig.add_subplot(gs[1, :2])
top12 = importances.head(12)
icolors = [BLUE if v > 0.15 else GREEN if v > 0.07 else "#888780" for v in top12.values]
ax3.barh(top12.index[::-1], top12.values[::-1], color=icolors[::-1], edgecolor="none")
ax3.set_title("Feature importance (Gradient Boosting)", fontsize=11)
ax3.set_xlabel("Importance score")

# Plot 4: Residuals
ax4 = fig.add_subplot(gs[1, 2])
residuals = y_test.values - best["preds"]
ax4.hist(residuals, bins=50, color=BLUE, alpha=0.7, edgecolor="none")
ax4.axvline(0, color=CORAL, linewidth=1.5, linestyle="--")
ax4.set_title("Residual distribution", fontsize=11)
ax4.set_xlabel("Residual ($)"); ax4.set_ylabel("Count")
ax4.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v/1000:.0f}k"))

# Plot 5: Price by fuel type
ax5 = fig.add_subplot(gs[2, 0])
fp = df.groupby("fuel")["selling_price"].median().sort_values(ascending=False)
ax5.bar(fp.index, fp.values, color=[BLUE,GREEN,PURPLE,CORAL][:len(fp)],
        edgecolor="none", width=0.5)
ax5.set_title("Median price by fuel type", fontsize=11); ax5.set_ylabel("Median price ($)")
ax5.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v/1000:.0f}k"))

# Plot 6: Price vs car age
ax6 = fig.add_subplot(gs[2, 1])
age_grp = df.groupby("car_age")["selling_price"].median()
ax6.plot(age_grp.index, age_grp.values, color=BLUE, linewidth=2)
ax6.fill_between(age_grp.index, age_grp.values, alpha=0.15, color=BLUE)
ax6.set_title("Median price vs car age", fontsize=11)
ax6.set_xlabel("Age (years)"); ax6.set_ylabel("Median price ($)")
ax6.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v/1000:.0f}k"))

# Plot 7: CV scores boxplot
ax7 = fig.add_subplot(gs[2, 2])
ax7.boxplot([cv_gb, cv_rf], labels=["Grad.Boost","Random\nForest"], patch_artist=True,
            medianprops=dict(color="white", linewidth=2),
            boxprops=dict(facecolor=BLUE, alpha=0.7),
            whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE),
            flierprops=dict(marker="o", color=CORAL, markersize=5))
ax7.set_title("5-fold CV R2 distribution", fontsize=11); ax7.set_ylabel("R2 score")

plt.savefig("car_price_prediction.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nPlot saved as car_price_prediction.png")

# ── 8. Predict New Cars ──────────────────────────────────────────────────────────

def predict_price(year, km_driven, engine, max_power, mileage, seats,
                  fuel="Petrol", seller_type="Individual",
                  transmission="Manual", owner="First Owner"):
    age       = 2024 - year
    km_yr     = km_driven / max(age, 1)
    p2w       = max_power / max(engine, 1)
    fuel_enc  = {"Petrol":0,"Diesel":1,"CNG":2,"Electric":3}.get(fuel, 0)
    sel_enc   = {"Individual":0,"Dealer":1,"Trustmark Dealer":2}.get(seller_type, 0)
    tr_enc    = {"Manual":0,"Automatic":1}.get(transmission, 0)
    own_enc   = {"First Owner":0,"Second Owner":1,"Third Owner":2,"Fourth & Above Owner":3}.get(owner, 0)
    row = pd.DataFrame([[year, age, km_driven, km_yr, engine, max_power,
                         p2w, mileage, seats, fuel_enc, sel_enc, tr_enc, own_enc]],
                       columns=features)
    return round(gb_model.predict(row)[0])

print("\n" + "=" * 55)
print("   SAMPLE PREDICTIONS")
print("=" * 55)
test_cars = [
    dict(year=2020, km_driven=25000,  engine=1500, max_power=115, mileage=18.5, seats=5, fuel="Petrol",   transmission="Manual",    owner="First Owner"),
    dict(year=2017, km_driven=80000,  engine=2000, max_power=140, mileage=14.2, seats=5, fuel="Diesel",   transmission="Automatic", owner="Second Owner"),
    dict(year=2022, km_driven=5000,   engine=1200, max_power=82,  mileage=22.0, seats=5, fuel="Petrol",   transmission="Manual",    owner="First Owner"),
    dict(year=2015, km_driven=120000, engine=1600, max_power=105, mileage=16.0, seats=5, fuel="Diesel",   transmission="Manual",    owner="Third Owner"),
    dict(year=2021, km_driven=10000,  engine=500,  max_power=150, mileage=0,    seats=5, fuel="Electric", transmission="Automatic", owner="First Owner"),
]
for t in test_cars:
    p = predict_price(**t)
    print(f"  {t['year']} | {t['fuel']:<8} | {t['transmission']:<9} | {t['km_driven']:>7,} km  ->  ${p:>8,.0f}")

print("\nDone.")
