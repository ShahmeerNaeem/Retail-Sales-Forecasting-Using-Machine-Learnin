# Rossmann store sales forecasting

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

base_dir = Path(__file__).resolve().parent
plots_dir = base_dir / "plots"
plots_dir.mkdir(exist_ok=True)

for file_name in ["train.csv", "store.csv", "test.csv"]:
    file_path = base_dir / file_name
    if not file_path.exists():
        raise FileNotFoundError(f"Missing required file: {file_path}")

train = pd.read_csv(base_dir / "train.csv", low_memory=False)
store = pd.read_csv(base_dir / "store.csv")
test = pd.read_csv(base_dir / "test.csv")

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (11, 5)


# Keep only rows that can be used for training.
df = train.merge(store, on="Store", how="left")
print("rows where store closed:", (df["Open"] == 0).sum())
df = df[df["Open"] == 1].copy()
df = df[df["Sales"] > 0].copy()

df["Date"] = pd.to_datetime(df["Date"])

# Fill missing competition fields with reasonable defaults.
df["CompetitionDistance"] = df["CompetitionDistance"].fillna(df["CompetitionDistance"].max())
df["CompetitionOpenSinceMonth"] = df["CompetitionOpenSinceMonth"].fillna(0)
df["CompetitionOpenSinceYear"] = df["CompetitionOpenSinceYear"].fillna(0)

for col in ["Promo2SinceWeek", "Promo2SinceYear"]:
    df[col] = df[col].fillna(0)
df["PromoInterval"] = df["PromoInterval"].fillna("None")

print("nulls left:\n", df.isnull().sum()[df.isnull().sum() > 0])

# Explore the main patterns before modeling.
monthly = df.set_index("Date").resample("M")["Sales"].mean()
monthly.plot(title="Average daily sales by month (all stores)")
plt.ylabel("Avg Sales")
plt.savefig(plots_dir / "monthly_sales.png", dpi=300, bbox_inches="tight")
plt.show()

promo_compare = df.groupby("Promo")["Sales"].mean()
print(promo_compare)
lift = (promo_compare[1] / promo_compare[0] - 1) * 100
print(f"promo lifts average sales by roughly {lift:.1f}%")

dow_sales = df.groupby("DayOfWeek")["Sales"].mean()
dow_sales.plot(kind="bar", title="Avg sales by day of week (1=Mon ... 7=Sun)")
plt.savefig(plots_dir / "sales_by_day_of_week.png", dpi=300, bbox_inches="tight")
plt.show()

sns.boxplot(data=df, x="StoreType", y="Sales")
plt.title("Sales spread by store type")
plt.savefig(plots_dir / "sales_by_store_type.png", dpi=300, bbox_inches="tight")
plt.show()

num_cols = ["Sales", "Customers", "CompetitionDistance", "Promo", "SchoolHoliday"]
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm")
plt.savefig(plots_dir / "feature_correlation.png", dpi=300, bbox_inches="tight")
plt.show()

# Create date, lag, and rolling features.
df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
df["Quarter"] = df["Date"].dt.quarter
df["IsWeekend"] = (df["DayOfWeek"] >= 6).astype(int)
df["IsStateHoliday"] = (df["StateHoliday"] != "0").astype(int)

comp_open = pd.to_datetime(
    dict(
        year=df["CompetitionOpenSinceYear"].replace(0, np.nan),
        month=df["CompetitionOpenSinceMonth"].replace(0, np.nan),
        day=1,
    ),
    errors="coerce",
)
df["CompetitionOpenMonths"] = ((df["Date"] - comp_open).dt.days / 30).clip(lower=0).fillna(0)

grp = df.groupby("Store")["Sales"]
df["Sales_Lag_7"] = grp.shift(7)
df["Sales_Lag_30"] = grp.shift(30)
df["Sales_RollMean_7"] = grp.transform(lambda s: s.shift(1).rolling(7).mean())
df["Sales_RollMean_30"] = grp.transform(lambda s: s.shift(1).rolling(30).mean())
df["Sales_RollMedian_7"] = grp.transform(lambda s: s.shift(1).rolling(7).median())
df["Sales_RollMax_7"] = grp.transform(lambda s: s.shift(1).rolling(7).max())
df["Sales_RollMin_7"] = grp.transform(lambda s: s.shift(1).rolling(7).min())

def days_since_last_promo(sub):
    last_promo_date = None
    out = []
    for date, promo in zip(sub["Date"], sub["Promo"]):
        if promo == 1:
            out.append(0)
            last_promo_date = date
        elif last_promo_date is not None:
            out.append((date - last_promo_date).days)
        else:
            out.append(np.nan)
    return pd.Series(out, index=sub.index)

df["DaysSinceLastPromo"] = df.groupby("Store", group_keys=False).apply(
    lambda s: days_since_last_promo(s[["Date", "Promo"]])
)

# Drop rows without enough history for the lag-based features.
before = len(df)
df = df.dropna(subset=["Sales_Lag_30", "Sales_RollMean_30"])
print(f"dropped {before - len(df)} rows without enough lag history")

# Convert categorical fields into model-friendly columns.
df = pd.get_dummies(df, columns=["StoreType", "Assortment"], drop_first=True)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

feature_cols = [
    c
    for c in df.columns
    if c not in ["Sales", "Date", "Customers", "StateHoliday", "PromoInterval", "Store"]
]

X = df[feature_cols]
y = df["Sales"]

# Use a time-based split so the validation set reflects future performance.
split_date = df["Date"].quantile(0.85, interpolation="nearest")
train_mask = df["Date"] < split_date
X_train, X_val = X[train_mask], X[~train_mask]
y_train, y_val = y[train_mask], y[~train_mask]

lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_val)

def report(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    print(f"{name:15s}  MAE={mae:8.1f}  RMSE={rmse:8.1f}  MAPE={mape:5.1f}%  R2={r2:.3f}")
    return dict(name=name, mae=mae, rmse=rmse, mape=mape, r2=r2)

results = [report("LinearReg", y_val, pred_lr)]

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

rf = RandomForestRegressor(n_estimators=200, max_depth=14, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
results.append(report("RandomForest", y_val, rf.predict(X_val)))

if xgb is not None:
    xgb_model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_train, y_train)
    results.append(report("XGBoost", y_val, xgb_model.predict(X_val)))
else:
    print("xgboost not installed; skipping XGBoost model.")

if lgb is not None:
    lgb_model = lgb.LGBMRegressor(
        n_estimators=600,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    lgb_model.fit(X_train, y_train)
    results.append(report("LightGBM", y_val, lgb_model.predict(X_val)))
else:
    print("lightgbm not installed; skipping LightGBM model.")

results_df = pd.DataFrame(results).sort_values("rmse")
print(results_df)

# Tune the strongest model and inspect the results.
if lgb is not None:
    param_grid = {
        "num_leaves": [31, 63, 127],
        "max_depth": [6, 8, 10, -1],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "n_estimators": [300, 500, 800],
        "min_child_samples": [10, 20, 40],
    }

    tscv = TimeSeriesSplit(n_splits=3)
    search = RandomizedSearchCV(
        lgb.LGBMRegressor(random_state=42),
        param_distributions=param_grid,
        n_iter=15,
        scoring="neg_root_mean_squared_error",
        cv=tscv,
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print("best params:", search.best_params_)

    best_model = search.best_estimator_
    results.append(report("LightGBM_tuned", y_val, best_model.predict(X_val)))
else:
    best_model = rf
    print("Using RandomForest as the final model because LightGBM is not available.")

# Plot the fit quality and error distribution.
final_pred = best_model.predict(X_val)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].scatter(y_val, final_pred, alpha=0.15, s=8)
axes[0].plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], "r--")
axes[0].set_xlabel("Actual")
axes[0].set_ylabel("Predicted")
axes[0].set_title("Actual vs Predicted")

resid = y_val - final_pred
axes[1].scatter(final_pred, resid, alpha=0.15, s=8)
axes[1].axhline(0, color="r", linestyle="--")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Residual")
axes[1].set_title("Residuals")

axes[2].hist(resid, bins=60)
axes[2].set_title("Error distribution")

plt.tight_layout()
plt.savefig(plots_dir / "model_error_analysis.png", dpi=300, bbox_inches="tight")
plt.show()

# Add simple explainability to understand the most important features.
try:
    import shap
except ImportError:
    shap = None

if shap is not None:
    explainer = shap.TreeExplainer(best_model)
    sample = X_val.sample(min(3000, len(X_val)), random_state=1)
    shap_values = explainer.shap_values(sample)

    shap.summary_plot(shap_values, sample, show=True)

    shap_importance = pd.DataFrame({
        "feature": X_val.columns,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0)
    }).sort_values("mean_abs_shap", ascending=False)
    print(shap_importance.head(15))
else:
    print("shap not installed; skipping explainability output.")

# Summarize the business-facing impact of promotions and weekends.
promo_effect = df.groupby("Promo")["Sales"].mean()
weekend_effect = df.groupby("IsWeekend")["Sales"].mean()

print("Promo effect (0 vs 1):\n", promo_effect)
print("\nWeekend effect (0=weekday, 1=weekend):\n", weekend_effect)
print(f"\nPromo lift: {(promo_effect[1]/promo_effect[0]-1)*100:.1f}%")
print(f"Weekend lift: {(weekend_effect[1]/weekend_effect[0]-1)*100:.1f}%")

# Save the fitted model, selected features, and SHAP results.
import joblib

models_dir = base_dir / "models"
models_dir.mkdir(exist_ok=True)

joblib.dump(best_model, models_dir / "lgb_model.pkl")
joblib.dump(feature_cols, models_dir / "feature_cols.pkl")

if shap is not None:
    shap_output_path = models_dir / "shap_values.npz"
    np.savez_compressed(shap_output_path, shap_values=shap_values)
    shap_importance.to_csv(models_dir / "shap_importance.csv", index=False)

print("saved.")