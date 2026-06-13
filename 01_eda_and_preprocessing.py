"""
01_eda_and_preprocessing.py
============================
EDA + full preprocessing pipeline for House Price Prediction.
Multicore via joblib.Parallel.

HOW TO RUN:
    1. Place this script in the same folder as your data file, OR
       set DATA_FILE below to the full path of your Excel file.
    2. pip install scikit-learn pandas numpy matplotlib seaborn joblib scipy openpyxl
    3. python 01_eda_and_preprocessing.py
"""

import os, sys, warnings, multiprocessing, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # saves to file — no GUI needed
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, delayed
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PATHS — auto-detected from script location, edit only if needed
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "Case_Study_1_Data.xlsx")   # ← rename if your file has a different name
CLEAN_OUT = os.path.join(BASE_DIR, "cleaned_data.csv")
FIGS_DIR  = os.path.join(BASE_DIR, "figures")
MODELS_DIR= os.path.join(BASE_DIR, "models")

os.makedirs(FIGS_DIR,   exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

N_CORES = multiprocessing.cpu_count()
print(f"[INFO] Using {N_CORES} CPU cores")
print(f"[INFO] Looking for data at: {DATA_FILE}")

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD
# ─────────────────────────────────────────────────────────────────────────────
if not os.path.exists(DATA_FILE):
    print(f"\n[ERROR] Data file not found: {DATA_FILE}")
    print("  → Put Case_Study_1_Data.xlsx in the same folder as this script, or edit DATA_FILE path above.")
    sys.exit(1)

df = pd.read_excel(DATA_FILE)
print(f"\n[LOAD] {df.shape[0]:,} rows x {df.shape[1]} columns")

# ─────────────────────────────────────────────────────────────────────────────
# 2. EDA
# ─────────────────────────────────────────────────────────────────────────────
print("\n[EDA] Missing values:")
missing     = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
miss_df     = pd.DataFrame({"missing": missing, "pct%": missing_pct})
print(miss_df[miss_df["missing"] > 0])

print("\n[EDA] Basic statistics:")
print(df.describe().T.round(2))

print("\n[EDA] Categorical value counts:")
for col in ["Location", "Condition", "Type"]:
    if col in df.columns:
        print(f"  {col}: {df[col].value_counts().to_dict()}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. FIGURES
# ─────────────────────────────────────────────────────────────────────────────
PALETTE = sns.color_palette("muted")
sns.set_theme(style="whitegrid", palette="muted")

# Fig 1 — Price distributions
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
df["Price"].dropna().hist(bins=60, ax=axes[0], color=PALETTE[0], edgecolor="white")
axes[0].set_title("Price Distribution", fontweight="bold")
axes[0].set_xlabel("Price ($)")
axes[0].xaxis.set_major_formatter(
    plt.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M" if x >= 1e6 else f"${x/1e3:.0f}K"))

np.log1p(df["Price"].dropna()).hist(bins=60, ax=axes[1], color=PALETTE[1], edgecolor="white")
axes[1].set_title("log(Price) Distribution", fontweight="bold")
axes[1].set_xlabel("log(Price)")

if "Condition" in df.columns:
    df.boxplot(column="Price", by="Condition", ax=axes[2], patch_artist=True)
    axes[2].set_title("Price by Condition", fontweight="bold")
    axes[2].yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"${x/1e3:.0f}K"))
plt.suptitle("")
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, "01_price_distributions.png"), dpi=130, bbox_inches="tight")
plt.close()
print("[FIG] Saved: 01_price_distributions.png")

# Fig 2 — Correlation heatmap
numeric_df = df[["Size","Bedrooms","Bathrooms","Year Built","Price"]].dropna()
corr = numeric_df.corr()
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn", center=0,
            square=True, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Matrix", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, "02_correlation_heatmap.png"), dpi=130, bbox_inches="tight")
plt.close()
print("[FIG] Saved: 02_correlation_heatmap.png")

# Fig 3 — Price by Location & Type
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, col in zip(axes, ["Location", "Type"]):
    if col in df.columns:
        order = df.groupby(col)["Price"].median().sort_values().index
        sns.boxplot(data=df, x=col, y="Price", order=order, palette="Set2", ax=ax)
        ax.set_title(f"Price by {col}", fontweight="bold")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x/1e3:.0f}K"))
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, "03_price_by_category.png"), dpi=130, bbox_inches="tight")
plt.close()
print("[FIG] Saved: 03_price_by_category.png")

# Fig 4 — Size vs Price scatter
fig, ax = plt.subplots(figsize=(8, 5))
sample    = df[["Size","Price","Condition"]].dropna().sample(min(5000, len(df)), random_state=42)
cond_map  = {"New": 4, "Good": 3, "Fair": 2, "Poor": 1}
colors    = sample["Condition"].map(cond_map).fillna(2)
sc = ax.scatter(sample["Size"], sample["Price"], c=colors, cmap="RdYlGn", alpha=0.4, s=10)
ax.set_xlabel("Size (sq ft)"); ax.set_ylabel("Price ($)")
ax.set_title("Size vs Price (colored by Condition)", fontweight="bold")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x/1e3:.0f}K"))
cbar = plt.colorbar(sc, ax=ax)
cbar.set_ticks([1,2,3,4]); cbar.set_ticklabels(["Poor","Fair","Good","New"])
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, "04_size_vs_price.png"), dpi=130, bbox_inches="tight")
plt.close()
print("[FIG] Saved: 04_size_vs_price.png")

# Fig 5 — Median price by decade built
fig, ax = plt.subplots(figsize=(9, 5))
valid      = df[["Year Built","Price"]].dropna()
decade     = (valid["Year Built"] // 10 * 10).astype(int)
decade_med = valid.groupby(decade)["Price"].median()
ax.bar(decade_med.index, decade_med.values, width=8, color=PALETTE[2], edgecolor="white")
ax.set_xlabel("Decade Built"); ax.set_ylabel("Median Price ($)")
ax.set_title("Median Price by Decade Built", fontweight="bold")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x/1e3:.0f}K"))
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, "05_price_by_decade.png"), dpi=130, bbox_inches="tight")
plt.close()
print("[FIG] Saved: 05_price_by_decade.png")

# ─────────────────────────────────────────────────────────────────────────────
# 4. PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
print("\n[PREPROCESS] Starting ...")
df_p = df.copy()

# Drop identifier
df_p.drop(columns=["Property ID"], inplace=True)

# Date engineering
df_p["Date Sold"]    = pd.to_datetime(df_p["Date Sold"], errors="coerce")
df_p["sale_year"]    = df_p["Date Sold"].dt.year.astype("float32")
df_p["sale_month"]   = df_p["Date Sold"].dt.month.astype("float32")
df_p["sale_quarter"] = df_p["Date Sold"].dt.quarter.astype("float32")
df_p.drop(columns=["Date Sold"], inplace=True)

# Property age
df_p["property_age"] = (df_p["sale_year"] - df_p["Year Built"]).clip(lower=0)

# Drop rows where Price is missing
n_before = len(df_p)
df_p     = df_p[df_p["Price"].notna()].copy()
print(f"  Dropped {n_before - len(df_p):,} rows with missing Price")

# Parallel imputation
cat_cols = ["Location", "Condition", "Type"]
num_cols = ["Size", "Bedrooms", "Bathrooms", "Year Built", "property_age"]

def fill_num(col): return col.fillna(col.median())
def fill_cat(col): return col.fillna(col.mode()[0] if len(col.mode()) > 0 else "Unknown")

filled_nums = Parallel(n_jobs=N_CORES)(delayed(fill_num)(df_p[c]) for c in num_cols if c in df_p.columns)
for col, series in zip([c for c in num_cols if c in df_p.columns], filled_nums):
    df_p[col] = series

filled_cats = Parallel(n_jobs=N_CORES)(delayed(fill_cat)(df_p[c]) for c in cat_cols if c in df_p.columns)
le_maps = {}
for col, series in zip([c for c in cat_cols if c in df_p.columns], filled_cats):
    df_p[col] = series
    le = LabelEncoder()
    df_p[col] = le.fit_transform(df_p[col].astype(str))
    le_maps[col] = le

# Outlier removal (IQR x3)
q1, q3  = df_p["Price"].quantile(0.25), df_p["Price"].quantile(0.75)
iqr     = q3 - q1
mask    = (df_p["Price"] >= q1 - 3*iqr) & (df_p["Price"] <= q3 + 3*iqr)
removed = (~mask).sum()
df_p    = df_p[mask].reset_index(drop=True)
print(f"  Removed {removed:,} price outlier rows")

# Log-transform target
df_p["log_price"] = np.log1p(df_p["Price"])
print(f"  Final clean dataset: {df_p.shape[0]:,} rows x {df_p.shape[1]} columns")

# Save outputs
df_p.to_csv(CLEAN_OUT, index=False)
print(f"[SAVE] cleaned_data.csv -> {CLEAN_OUT}")

with open(os.path.join(MODELS_DIR, "label_encoders.pkl"), "wb") as f:
    pickle.dump(le_maps, f)
print(f"[SAVE] label_encoders.pkl -> {MODELS_DIR}")
print("\n[DONE] Run 02_modeling.py next.")
