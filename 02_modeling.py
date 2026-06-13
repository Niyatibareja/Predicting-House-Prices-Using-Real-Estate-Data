"""
@NiyatiBareja


Model training, evaluation and saving best model artifact.
Multicore via n_jobs=-1 and joblib.Parallel.

HOW TO RUN (after 01_eda_and_preprocessing.py):
    python 02_modeling.py
"""

import os, sys, warnings, multiprocessing, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed, dump
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore")


BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
CLEAN_PATH = os.path.join(BASE_DIR, "cleaned_data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
FIGS_DIR   = os.path.join(BASE_DIR, "figures")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIGS_DIR,   exist_ok=True)

RANDOM_STATE = 42
N_CORES      = multiprocessing.cpu_count()
print(f"[INFO] {N_CORES} CPU cores available")


if not os.path.exists(CLEAN_PATH):
    print(f"\n[ERROR] cleaned_data.csv not found at: {CLEAN_PATH}")
    print("  -> Run 01_eda_and_preprocessing.py first.")
    sys.exit(1)

df = pd.read_csv(CLEAN_PATH)
FEATURE_COLS = [c for c in df.columns if c not in ["Price", "log_price"]]
X = df[FEATURE_COLS].values
y = df["log_price"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE)
print(f"[DATA] Train: {X_train.shape}  |  Test: {X_test.shape}")
print(f"[DATA] Features: {FEATURE_COLS}")

# Use 50k sample for speed (GBM on 200k rows takes very long on a laptop)
idx = np.random.RandomState(42).choice(len(X_train), min(50000, len(X_train)), replace=False)
Xs, ys = X_train[idx], y_train[idx]
print(f"[INFO] Training on {len(Xs):,} sample rows (of {len(X_train):,} total)")


def evaluate(name, model, Xt, yt):
    yp_log  = model.predict(Xt)
    yp      = np.expm1(yp_log)
    yt_orig = np.expm1(yt)
    rmse = np.sqrt(mean_squared_error(yt_orig, yp))
    mae  = mean_absolute_error(yt_orig, yp)
    r2   = r2_score(yt_orig, yp)
    mape = np.mean(np.abs((yt_orig - yp) / (yt_orig + 1))) * 100
    print(f"  {name:<30}  RMSE=${rmse:>10,.0f}  MAE=${mae:>10,.0f}  R2={r2:.4f}  MAPE={mape:.1f}%")
    return {"Model": name, "RMSE": rmse, "MAE": mae, "R2": r2, "MAPE%": round(mape, 2)}


models = {
    "Ridge": Ridge(alpha=50),
    "RandomForest": RandomForestRegressor(
        n_estimators=200, min_samples_leaf=2, n_jobs=N_CORES, random_state=RANDOM_STATE),
    "GBM": GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        subsample=0.8, random_state=RANDOM_STATE),
}

print("\n[MODELING] Training models ...")
results = []
trained = {}

# Train Ridge separately 
def train_one(name, model):
    t0 = time.time()
    model.fit(Xs, ys)
    return name, model, round(time.time() - t0, 1)

# Linear models in parallel
lin_out = Parallel(n_jobs=min(N_CORES, 1))(
    delayed(train_one)(n, m) for n, m in [("Ridge", models["Ridge"])])
for name, model, t in lin_out:
    trained[name] = model
    m = evaluate(name, model, X_test, y_test)
    m["Time_s"] = t; results.append(m)

# Tree models (use internal n_jobs)
for name in ["RandomForest", "GBM"]:
    n, model, t = train_one(name, models[name])
    trained[name] = model
    m = evaluate(name, model, X_test, y_test)
    m["Time_s"] = t; results.append(m)

results_df = pd.DataFrame(results).sort_values("RMSE")
print("\n[LEADERBOARD]")
print(results_df.to_string(index=False))
results_df.to_csv(os.path.join(MODELS_DIR, "model_leaderboard.csv"), index=False)


best_name  = results_df.iloc[0]["Model"]
best_model = trained[best_name]
print(f"\n[BEST MODEL] {best_name}")

kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = cross_val_score(
    best_model, Xs, ys,
    scoring="neg_root_mean_squared_error", cv=kf, n_jobs=N_CORES)
rmse_cv = -cv_scores
print(f"[CV] 5-Fold RMSE (log scale): {rmse_cv.mean():.4f} +/- {rmse_cv.std():.4f}")



# Feature importance
if hasattr(best_model, "feature_importances_"):
    imp    = best_model.feature_importances_
    imp_df = pd.DataFrame({"Feature": FEATURE_COLS, "Importance": imp}).sort_values("Importance", ascending=False)
    print("\n[FEATURE IMPORTANCE]")
    print(imp_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 6))
    colors  = plt.cm.viridis(np.linspace(0.2, 0.85, len(imp_df)))
    ax.barh(imp_df["Feature"][::-1], imp_df["Importance"][::-1], color=colors)
    ax.set_xlabel("Importance"); ax.set_title(f"Feature Importances — {best_name}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS_DIR, "06_feature_importance.png"), dpi=130, bbox_inches="tight")
    plt.close()
    print("[FIG] Saved: 06_feature_importance.png")

# Actual vs Predicted
y_pred = np.expm1(best_model.predict(X_test))
y_true = np.expm1(y_test)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sidx = np.random.choice(len(y_true), min(3000, len(y_true)), replace=False)
axes[0].scatter(y_true[sidx]/1e3, y_pred[sidx]/1e3, alpha=0.2, s=5, color="steelblue")
mn, mx = y_true.min()/1e3, y_true.max()/1e3
axes[0].plot([mn, mx], [mn, mx], "r--", lw=1.5)
axes[0].set_xlabel("Actual Price ($K)"); axes[0].set_ylabel("Predicted Price ($K)")
axes[0].set_title("Actual vs Predicted", fontweight="bold")

residuals = (y_true - y_pred) / 1e3
axes[1].scatter(y_pred[sidx]/1e3, residuals[sidx], alpha=0.2, s=5, color="darkorange")
axes[1].axhline(0, color="red", linestyle="--", lw=1.5)
axes[1].set_xlabel("Predicted Price ($K)"); axes[1].set_ylabel("Residual ($K)")
axes[1].set_title("Residual Plot", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, "07_actual_vs_predicted.png"), dpi=130, bbox_inches="tight")
plt.close()
print("[FIG] Saved: 07_actual_vs_predicted.png")


artifacts = {
    "model":         best_model,
    "model_name":    best_name,
    "feature_names": FEATURE_COLS,
    "test_rmse":     float(np.sqrt(mean_squared_error(y_true, y_pred))),
    "test_r2":       float(r2_score(y_true, y_pred)),
    "test_mae":      float(mean_absolute_error(y_true, y_pred)),
}
model_path = os.path.join(MODELS_DIR, "best_model.pkl")
dump(artifacts, model_path, compress=3)

print(f"\n[SAVE] best_model.pkl -> {model_path}")
print(f"\n{'='*50}")
print(f"  BEST MODEL : {best_name}")
print(f"  Test RMSE  : ${artifacts['test_rmse']:,.0f}")
print(f"  Test R2    : {artifacts['test_r2']:.4f}")
print(f"  Test MAE   : ${artifacts['test_mae']:,.0f}")
print(f"{'='*50}")
print("\n[DONE] Run api/main.py next for deployment.")
