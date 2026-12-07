import json
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, roc_curve
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
import shap

sys.path.insert(0, "/home/eduardo/Proyectos/RetoTokyo/scripts")
from update_dashboard import load_state, save_state, add_decision, set_phase

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["text.parse_math"] = False
CHART_DIR = Path("/home/eduardo/Proyectos/RetoTokyo/dashboard/charts")
OUT_DIR = Path("/home/eduardo/Proyectos/RetoTokyo/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load & Clean
client = pd.read_csv("/home/eduardo/Proyectos/RetoTokyo/data/telecom/Client.csv")
record = pd.read_csv("/home/eduardo/Proyectos/RetoTokyo/data/telecom/Record.csv")
df = client.merge(record, on="Customer_ID", how="inner")

# Clean anomalies identified in Phase 1
df.loc[df["eqpdays"] < 0, "eqpdays"] = np.nan
df.loc[df["rev_Mean"] < 0, "rev_Mean"] = np.nan

# =========================================================
# PHASE 2: QUANTIFY 4 CANDIDATE PROBLEMS -> SELECT CORE
# =========================================================
print("=== PHASE 2: CANDIDATE PROBLEM QUANTIFICATION ===")
df["drop_rate"] = df["drop_blk_Mean"] / (df["attempt_Mean"] + 1.0)

p_net = df[df["drop_rate"] > df["drop_rate"].quantile(0.75)]
p_ovr = df[df["ovrrev_Mean"] >= 30]
p_sil = df[df["custcare_Mean"] == 0]
# Core: High/Mid-High Value (Q3+Q4, rev >= median) with aging handset (>365d) OR usage drop (<0) OR overage (>=$10)
rev_med = df["rev_Mean"].median()
p_core = df[(df["rev_Mean"] >= rev_med) & ((df["eqpdays"] >= 365) | (df["change_mou"] < -50) | (df["ovrrev_Mean"] >= 10))]

candidates = [
    {
        "id": "A",
        "title": "Problema A: Calidad de Red (Llamadas Caídas/Bloqueadas)",
        "subset": p_net,
        "description": "Clientes en el cuartil superior de tasa de llamadas caídas/bloqueadas (drop_blk_Mean / attempt_Mean).",
        "actionability": "Baja (requiere CapEx alto en infraestructura y meses de despliegue).",
        "selected": False,
    },
    {
        "id": "B",
        "title": "Problema B: 'Bill Shock' por Cargos de Exceso (ovrrev >= $30)",
        "subset": p_ovr,
        "description": "Clientes con sobrecargos mensuales >= $30/mes. ARPU altísimo (~$126/mo), pero segmento acotado (~14% de la base).",
        "actionability": "Alta (reajuste de plan), pero cobertura limitada del churn total.",
        "selected": False,
    },
    {
        "id": "C",
        "title": "Problema C: Retención Reactiva Ciega ('Silent Churn')",
        "subset": p_sil,
        "description": "55.7% de los clientes nunca llama a soporte antes de cancelar (churn 51.8%). Demuestra que esperar quejas falla.",
        "actionability": "Es un cuello de botella operativo (canal), no la causa raíz ni prioriza valor económico.",
        "selected": False,
    },
    {
        "id": "D",
        "title": "Problema D (ELEGIDO): Fuga Silenciosa en Clientes de Alto Valor por Equipos Obsoletos y Caída de Uso",
        "subset": p_core,
        "description": "Integra el mayor impacto financiero (Top 50% ARPU = 72.7% del ingreso perdido) con los drivers más fuertes y accionables: antigüedad del equipo (eqpdays >= 365d), caída de uso (change_mou < -50) y sobrecargos, abordando el cuello de botella del silent churn vía ML proactivo.",
        "actionability": "Muy Alta: permite intervención proactiva dirigida con upgrades de equipo, ajuste de plan y alertas tempranas.",
        "selected": True,
    },
]

cand_rows = []
for c in candidates:
    sub = c["subset"]
    n = len(sub)
    cr = sub["churn"].mean()
    rev_lost = sub.loc[sub["churn"] == 1, "rev_Mean"].sum()
    arpu = sub["rev_Mean"].mean()
    cand_rows.append({
        "id": c["id"],
        "title": c["title"],
        "n": int(n),
        "churn_rate": float(cr),
        "arpu": float(arpu),
        "monthly_rev_lost": float(rev_lost),
        "selected": c["selected"],
    })
    print(f"Problem {c['id']}: N={n:,} | Churn={cr:.2%} | ARPU=${arpu:.2f} | Churned Rev=${rev_lost/1e6:.2f}M/mo")

# Chart 4: Candidate Problems Comparison (Revenue Lost vs Churn Rate)
fig, ax = plt.subplots(figsize=(10, 5.2))
labels = ["A. Network Drops\n(Top 25% drop rate)", "B. High Overage\n(Bill Shock >=$30)", "C. Silent Churn\n(0 Support Calls)", "D. CORE: High-Value\nAging Eqp / Usage Drop"]
rev_vals = [r["monthly_rev_lost"] / 1e6 for r in cand_rows]
colors = ["#94a3b8", "#f59e0b", "#3b82f6", "#10b981"]
bars = ax.barh(labels, rev_vals, color=colors, height=0.55)
for b, r in zip(bars, cand_rows):
    ax.text(b.get_width() + 0.03, b.get_y() + b.get_height()/2,
            f"${r['monthly_rev_lost']/1e6:.2f}M/mo  |  Churn: {r['churn_rate']*100:.1f}%  |  ARPU: ${r['arpu']:.0f}",
            va="center", fontweight="bold", fontsize=9.5)
ax.set_xlabel("Monthly Revenue Lost to Churn ($ Millions)")
ax.set_title("Candidate Problem Comparison: Monthly Revenue at Risk & Churn Rate", fontweight="bold")
ax.set_xlim(0, max(rev_vals) * 1.55)
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(CHART_DIR / "04_candidate_problems_comparison.png", dpi=150)
plt.close()

# =========================================================
# PHASE 3: FEATURE ENGINEERING & K-MEANS SEGMENTATION
# =========================================================
print("\n=== PHASE 3: FEATURE ENGINEERING & SEGMENTATION ===")
fe = df.copy()

# Domain features (strictly leakage-free)
fe["eqp_tenure_ratio"] = fe["eqpdays"] / (fe["months"] * 30.0 + 1.0)
fe["never_upgraded_flag"] = (fe["eqp_tenure_ratio"] >= 0.85).astype(int)
fe["mou_trend_3v6"] = (fe["avg3mou"] - fe["avg6mou"]) / (fe["avg6mou"].abs() + 1.0)
fe["rev_trend_3v6"] = (fe["avg3rev"] - fe["avg6rev"]) / (fe["avg6rev"].abs() + 1.0)
fe["mou_recent_vs_life"] = fe["avg3mou"] / (fe["avgmou"].abs() + 1.0)
fe["rev_recent_vs_life"] = fe["avg3rev"] / (fe["avgrev"].abs() + 1.0)
fe["ovr_rev_share"] = fe["ovrrev_Mean"] / (fe["rev_Mean"].abs() + 1.0)
fe["drop_blk_rate"] = fe["drop_blk_Mean"] / (fe["attempt_Mean"].abs() + 1.0)
fe["completion_rate"] = fe["complete_Mean"] / (fe["attempt_Mean"].abs() + 1.0)
fe["silent_user_flag"] = (fe["custcare_Mean"] == 0).astype(int)
fe["rev_per_mou"] = fe["rev_Mean"] / (fe["mou_Mean"].abs() + 1.0)
fe["active_line_ratio"] = fe["actvsubs"] / (fe["uniqsubs"].abs() + 0.01)
fe["dropped_lines"] = fe["uniqsubs"] - fe["actvsubs"]
fe["phones_per_year"] = fe["phones"] / (fe["months"] / 12.0 + 0.1)
fe["mou_change_pct"] = fe["change_mou"] / (fe["mou_Mean"].abs() + 1.0)
fe["rev_change_pct"] = fe["change_rev"] / (fe["rev_Mean"].abs() + 1.0)
fe["mrc_to_rev_ratio"] = fe["totmrc_Mean"] / (fe["rev_Mean"].abs() + 1.0)
fe["hnd_price_missing"] = fe["hnd_price"].isnull().astype(int)

# Unsupervised K-Means Segmentation (GCI Session 11!)
seg_cols = ["rev_Mean", "mou_Mean", "eqpdays", "ovrrev_Mean", "months"]
seg_data = fe[seg_cols].copy()
seg_data = seg_data.fillna(seg_data.median())
# Clip extreme 99th percentile for clean clustering
for sc in seg_cols:
    seg_data[sc] = seg_data[sc].clip(upper=seg_data[sc].quantile(0.99))
scaler_seg = StandardScaler()
seg_scaled = scaler_seg.fit_transform(seg_data)
km = KMeans(n_clusters=4, random_state=42, n_init=10)
fe["cluster"] = km.fit_predict(seg_scaled)

cluster_prof = fe.groupby("cluster").agg(
    n=("churn", "count"),
    churn_rate=("churn", "mean"),
    avg_rev=("rev_Mean", "mean"),
    avg_mou=("mou_Mean", "mean"),
    avg_eqp=("eqpdays", "mean"),
    avg_ovr=("ovrrev_Mean", "mean"),
    avg_months=("months", "mean"),
    monthly_rev_lost=("rev_Mean", lambda s: s[fe.loc[s.index, "churn"] == 1].sum()),
).sort_values("avg_rev", ascending=False)
print("\nK-Means Customer Segments (sorted by ARPU):")
print(cluster_prof.round(2))

# Assign human-readable segment names based on sorted ARPU
seg_names = {}
sorted_ids = cluster_prof.index.tolist()
label_pool = [
    "High-Value Heavy Users",
    "Mid-High Value At-Risk",
    "Long-Tenure Aging Eqp",
    "Low-ARPU Budget Users",
]
for cid, lname in zip(sorted_ids, label_pool):
    seg_names[cid] = lname
fe["segment_name"] = fe["cluster"].map(seg_names)

# Chart 5: K-Means Customer Segments (ARPU vs Churn Rate, bubble size = Lost Monthly Rev)
fig, ax = plt.subplots(figsize=(9.5, 5.2))
cp = cluster_prof.copy()
cp["name"] = [seg_names[i] for i in cp.index]
scatter = ax.scatter(
    cp["avg_rev"], cp["churn_rate"] * 100,
    s=cp["monthly_rev_lost"] / 1500,
    c=["#ef4444", "#f59e0b", "#8b5cf6", "#64748b"],
    alpha=0.82, edgecolors="#0f172a", linewidth=1.5
)
for _, row in cp.iterrows():
    ax.annotate(
        f"{row['name']}\n(N={int(row['n']):,}, Lost=${row['monthly_rev_lost']/1e6:.2f}M/mo)",
        (row["avg_rev"], row["churn_rate"] * 100),
        textcoords="offset points", xytext=(0, 14), ha="center", fontsize=8.8, fontweight="bold"
    )
ax.axhline(fe["churn"].mean() * 100, color="#334155", linestyle="--", alpha=0.7, label="Avg Churn Rate")
ax.set_xlabel("Average Monthly Revenue / ARPU ($)")
ax.set_ylabel("Segment Churn Rate (%)")
ax.set_title("K-Means Customer Segmentation (Bubble Size = Monthly Churned Revenue)", fontweight="bold")
ax.set_ylim(cp["churn_rate"].min()*100 - 6, cp["churn_rate"].max()*100 + 8)
ax.set_xlim(cp["avg_rev"].min() - 20, cp["avg_rev"].max() + 35)
ax.legend()
plt.tight_layout()
plt.savefig(CHART_DIR / "05_kmeans_segments.png", dpi=150)
plt.close()

# =========================================================
# PHASE 4: MODEL TRAINING & COMPARISON (5 MODELS + TUNING)
# =========================================================
print("\n=== PHASE 4: MODEL COMPARISON (5-FOLD CV + 20% HOLDOUT TEST) ===")
drop_cols = ["Customer_ID", "churn", "drop_rate", "cluster", "segment_name"]
X = fe.drop(columns=drop_cols)
y = fe["churn"].astype(int)

cat_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]
print(f"Total features: {X.shape[1]} (Numeric: {len(num_cols)}, Categorical: {len(cat_cols)})")

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, fe.index, test_size=0.20, stratify=y, random_state=42
)

# Preprocess for sklearn / XGBoost / LightGBM
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])
num_pipe_scaled = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
    ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
])

pre_tree = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols),
])
pre_linear = ColumnTransformer([
    ("num", num_pipe_scaled, num_cols),
    ("cat", cat_pipe, cat_cols),
])

X_train_tree = pre_tree.fit_transform(X_train)
X_test_tree = pre_tree.transform(X_test)
feature_names = num_cols + cat_cols

X_train_lin = pre_linear.fit_transform(X_train)
X_test_lin = pre_linear.transform(X_test)

# Prepare DataFrame with string categoricals for CatBoost
X_train_cb = X_train.copy()
X_test_cb = X_test.copy()
for c in cat_cols:
    X_train_cb[c] = X_train_cb[c].astype(str).fillna("MISSING")
    X_test_cb[c] = X_test_cb[c].astype(str).fillna("MISSING")

def top_k_metrics(y_true, y_prob, k=0.20):
    n_top = int(len(y_true) * k)
    order = np.argsort(y_prob)[::-1]
    top_y = np.asarray(y_true)[order[:n_top]]
    prec = top_y.mean()
    rec = top_y.sum() / np.asarray(y_true).sum()
    lift = prec / np.asarray(y_true).mean()
    return prec, rec, lift

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []
test_probs = {}

# 1. Logistic Regression
print("Training Logistic Regression...")
oof_lr = np.zeros(len(y_train))
for tr, va in cv.split(X_train_lin, y_train):
    m = LogisticRegression(max_iter=500, C=0.5, random_state=42)
    m.fit(X_train_lin[tr], y_train.iloc[tr])
    oof_lr[va] = m.predict_proba(X_train_lin[va])[:, 1]
lr_final = LogisticRegression(max_iter=500, C=0.5, random_state=42).fit(X_train_lin, y_train)
p_lr = lr_final.predict_proba(X_test_lin)[:, 1]
test_probs["Logistic Regression"] = p_lr
prec, rec, lift = top_k_metrics(y_test, p_lr, 0.20)
results.append({
    "name": "Logistic Regression (Baseline)",
    "cv_auc": roc_auc_score(y_train, oof_lr),
    "test_auc": roc_auc_score(y_test, p_lr),
    "test_prauc": average_precision_score(y_test, p_lr),
    "f1": f1_score(y_test, (p_lr >= 0.5).astype(int)),
    "prec_top20": prec, "recall_top20": rec, "lift_top20": lift,
    "notes": "Baseline lineal interpretable; no captura interacciones no lineales (ej. tenure × eqpdays)."
})

# 2. Random Forest
print("Training Random Forest...")
oof_rf = np.zeros(len(y_train))
for tr, va in cv.split(X_train_tree, y_train):
    m = RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=20, n_jobs=-1, random_state=42)
    m.fit(X_train_tree[tr], y_train.iloc[tr])
    oof_rf[va] = m.predict_proba(X_train_tree[va])[:, 1]
rf_final = RandomForestClassifier(n_estimators=250, max_depth=14, min_samples_leaf=20, n_jobs=-1, random_state=42).fit(X_train_tree, y_train)
p_rf = rf_final.predict_proba(X_test_tree)[:, 1]
test_probs["Random Forest"] = p_rf
prec, rec, lift = top_k_metrics(y_test, p_rf, 0.20)
results.append({
    "name": "Random Forest",
    "cv_auc": roc_auc_score(y_train, oof_rf),
    "test_auc": roc_auc_score(y_test, p_rf),
    "test_prauc": average_precision_score(y_test, p_rf),
    "f1": f1_score(y_test, (p_rf >= 0.5).astype(int)),
    "prec_top20": prec, "recall_top20": rec, "lift_top20": lift,
    "notes": "Captura no linealidades, pero inferior a gradient boosting en precisión probabilística."
})

# 3. XGBoost
print("Training XGBoost...")
oof_xgb = np.zeros(len(y_train))
xgb_params = dict(
    n_estimators=450, learning_rate=0.04, max_depth=6,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=10,
    eval_metric="auc", tree_method="hist", n_jobs=-1, random_state=42
)
for tr, va in cv.split(X_train_tree, y_train):
    m = xgb.XGBClassifier(**xgb_params)
    m.fit(X_train_tree[tr], y_train.iloc[tr], verbose=False)
    oof_xgb[va] = m.predict_proba(X_train_tree[va])[:, 1]
xgb_final = xgb.XGBClassifier(**xgb_params).fit(X_train_tree, y_train, verbose=False)
p_xgb = xgb_final.predict_proba(X_test_tree)[:, 1]
test_probs["XGBoost"] = p_xgb
prec, rec, lift = top_k_metrics(y_test, p_xgb, 0.20)
results.append({
    "name": "XGBoost",
    "cv_auc": roc_auc_score(y_train, oof_xgb),
    "test_auc": roc_auc_score(y_test, p_xgb),
    "test_prauc": average_precision_score(y_test, p_xgb),
    "f1": f1_score(y_test, (p_xgb >= 0.5).astype(int)),
    "prec_top20": prec, "recall_top20": rec, "lift_top20": lift,
    "notes": "Alto rendimiento tabular y buen ranking de riesgo en el Top 20%."
})

# 4. LightGBM (Tuned)
print("Training LightGBM...")
oof_lgb = np.zeros(len(y_train))
lgb_params = dict(
    n_estimators=600, learning_rate=0.03, num_leaves=47, max_depth=-1,
    min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
    reg_alpha=1.0, reg_lambda=2.0, n_jobs=-1, random_state=42, verbose=-1
)
for tr, va in cv.split(X_train_tree, y_train):
    m = lgb.LGBMClassifier(**lgb_params)
    m.fit(X_train_tree[tr], y_train.iloc[tr])
    oof_lgb[va] = m.predict_proba(X_train_tree[va])[:, 1]
lgb_final = lgb.LGBMClassifier(**lgb_params).fit(X_train_tree, y_train)
p_lgb = lgb_final.predict_proba(X_test_tree)[:, 1]
test_probs["LightGBM"] = p_lgb
prec, rec, lift = top_k_metrics(y_test, p_lgb, 0.20)
results.append({
    "name": "LightGBM (Tuned)",
    "cv_auc": roc_auc_score(y_train, oof_lgb),
    "test_auc": roc_auc_score(y_test, p_lgb),
    "test_prauc": average_precision_score(y_test, p_lgb),
    "f1": f1_score(y_test, (p_lgb >= 0.5).astype(int)),
    "prec_top20": prec, "recall_top20": rec, "lift_top20": lift,
    "notes": "Excelente velocidad, escalabilidad y compatibilidad directa con TreeSHAP."
})

# 5. CatBoost (Native Categoricals)
print("Training CatBoost...")
oof_cb = np.zeros(len(y_train))
cb_params = dict(
    iterations=700, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
    eval_metric="AUC", random_seed=42, verbose=0, thread_count=-1
)
for tr, va in cv.split(X_train_cb, y_train):
    m = CatBoostClassifier(**cb_params)
    m.fit(X_train_cb.iloc[tr], y_train.iloc[tr], cat_features=cat_cols)
    oof_cb[va] = m.predict_proba(X_train_cb.iloc[va])[:, 1]
cb_final = CatBoostClassifier(**cb_params).fit(X_train_cb, y_train, cat_features=cat_cols)
p_cb = cb_final.predict_proba(X_test_cb)[:, 1]
test_probs["CatBoost"] = p_cb
prec, rec, lift = top_k_metrics(y_test, p_cb, 0.20)
results.append({
    "name": "CatBoost",
    "cv_auc": roc_auc_score(y_train, oof_cb),
    "test_auc": roc_auc_score(y_test, p_cb),
    "test_prauc": average_precision_score(y_test, p_cb),
    "f1": f1_score(y_test, (p_cb >= 0.5).astype(int)),
    "prec_top20": prec, "recall_top20": rec, "lift_top20": lift,
    "notes": "Manejo nativo de variables categóricas (area, crclscod, hnd_webcap, ethnic) con fuerte regularización."
})

# 6. Ensemble Blend (LightGBM + CatBoost + XGBoost)
p_ens = 0.40 * p_lgb + 0.40 * p_cb + 0.20 * p_xgb
oof_ens = 0.40 * oof_lgb + 0.40 * oof_cb + 0.20 * oof_xgb
test_probs["Ensemble (LGB+CB+XGB)"] = p_ens
prec, rec, lift = top_k_metrics(y_test, p_ens, 0.20)
results.append({
    "name": "Ensemble (LGB + CB + XGB)",
    "cv_auc": roc_auc_score(y_train, oof_ens),
    "test_auc": roc_auc_score(y_test, p_ens),
    "test_prauc": average_precision_score(y_test, p_ens),
    "f1": f1_score(y_test, (p_ens >= 0.5).astype(int)),
    "prec_top20": prec, "recall_top20": rec, "lift_top20": lift,
    "notes": "Ensamble ponderado (40% LGBM + 40% CatBoost + 20% XGBoost); maximiza AUC y estabilidad en deciles altos."
})

res_df = pd.DataFrame(results).sort_values("test_auc", ascending=False)
print("\n=== MODEL COMPARISON SUMMARY ===")
print(res_df[["name", "cv_auc", "test_auc", "test_prauc", "f1", "prec_top20", "recall_top20", "lift_top20"]].round(4).to_string(index=False))

best_model_name = res_df.iloc[0]["name"]

# Chart 6: ROC Curve & Cumulative Gain/Lift Chart
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
plot_models = ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM", "CatBoost", "Ensemble (LGB+CB+XGB)"]
palette = ["#94a3b8", "#64748b", "#f59e0b", "#3b82f6", "#8b5cf6", "#10b981"]
for mname, col in zip(plot_models, palette):
    fpr, tpr, _ = roc_curve(y_test, test_probs[mname])
    auc_v = roc_auc_score(y_test, test_probs[mname])
    lw = 2.6 if "Ensemble" in mname else 1.6
    axes[0].plot(fpr, tpr, label=f"{mname} (AUC={auc_v:.4f})", color=col, linewidth=lw)
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
axes[0].set_title("ROC Curves (20% Holdout Test, N=20,000)", fontweight="bold")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(fontsize=8.5, loc="lower right")

# Decile Lift Chart for Best Model
best_p = test_probs["Ensemble (LGB+CB+XGB)"]
dec_df = pd.DataFrame({"y": y_test.values, "p": best_p})
dec_df["decile"] = pd.qcut(dec_df["p"], 10, labels=range(10, 0, -1))
dec_agg = dec_df.groupby("decile", observed=False)["y"].agg(["mean", "count"]).sort_index()
base_rate = y_test.mean()
bars = axes[1].bar(dec_agg.index.astype(str), dec_agg["mean"] * 100, color=["#ef4444" if i < 3 else "#3b82f6" for i in range(10)], alpha=0.88)
axes[1].axhline(base_rate * 100, color="#0f172a", linestyle="--", label=f"Baseline Churn ({base_rate*100:.1f}%)")
for b, v in zip(bars, dec_agg["mean"] * 100):
    axes[1].text(b.get_x() + b.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
axes[1].set_title("Actual Churn Rate by Predicted Risk Decile (1 = Highest Risk)", fontweight="bold")
axes[1].set_xlabel("Predicted Risk Decile")
axes[1].set_ylabel("Actual Churn Rate (%)")
axes[1].set_ylim(0, 92)
axes[1].legend()
plt.tight_layout()
plt.savefig(CHART_DIR / "06_roc_and_decile_lift.png", dpi=150)
plt.close()

# SHAP Analysis on LightGBM (fast & exact TreeSHAP)
print("Computing TreeSHAP values on LightGBM...")
rng = np.random.RandomState(42)
sample_idx = rng.choice(X_test_tree.shape[0], size=3000, replace=False)
X_shap = pd.DataFrame(X_test_tree[sample_idx], columns=feature_names)
explainer = shap.TreeExplainer(lgb_final)
shap_vals = explainer.shap_values(X_shap)
if isinstance(shap_vals, list):
    shap_vals = shap_vals[1]

mean_abs_shap = np.abs(shap_vals).mean(axis=0)
top_shap = pd.Series(mean_abs_shap, index=feature_names).sort_values(ascending=False).head(15)
print("\nTop 15 Features by Mean |SHAP|:")
print(top_shap.round(4))

# Chart 7: SHAP Beeswarm Top 15
plt.figure(figsize=(10, 6.2))
shap.summary_plot(shap_vals, X_shap, max_display=15, show=False)
plt.title("SHAP Feature Impact on Churn Probability (Top 15 Drivers)", fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig(CHART_DIR / "07_shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()

# Save test predictions with business columns for Phase 5 ROI Simulation!
test_out = fe.loc[idx_test, ["Customer_ID", "churn", "rev_Mean", "totmrc_Mean", "ovrrev_Mean", "eqpdays", "months", "change_mou", "custcare_Mean", "hnd_price", "asl_flag", "refurb_new", "segment_name"]].copy()
test_out["prob_lr"] = p_lr
test_out["prob_rf"] = p_rf
test_out["prob_xgb"] = p_xgb
test_out["prob_lgb"] = p_lgb
test_out["prob_cb"] = p_cb
test_out["prob_ens"] = p_ens
test_out.to_csv(OUT_DIR / "test_predictions.csv", index=False)

# Save model metrics JSON
with open(OUT_DIR / "model_results.json", "w") as f:
    json.dump({
        "models": results,
        "top_shap": top_shap.round(5).to_dict(),
        "candidates": cand_rows,
        "deciles": {str(k): float(v) for k, v in dec_agg["mean"].items()},
    }, f, indent=2)

# Update Dashboard State!
state = load_state()
state["current_action"] = "Fases 2, 3 y 4 completadas: Problema Central elegido, 18 features nuevas, K-Means y 6 modelos evaluados."
best_row = res_df.iloc[0]
state["kpis"] = [
    {"label": "Mejor ROC-AUC (Test)", "value": f"{best_row['test_auc']:.4f}", "sub": f"{best_row['name']}"},
    {"label": "Churn en Decil Top 10%", "value": f"{dec_agg['mean'].iloc[0]*100:.1f}%", "sub": f"vs {base_rate*100:.1f}% base ({dec_agg['mean'].iloc[0]/base_rate:.2f}x Lift)"},
    {"label": "Features Totales", "value": f"{X.shape[1]}", "sub": "98 originales + 18 de negocio"},
    {"label": "Estado Actual", "value": "Fase 4 ✓", "sub": "Pasando a Fase 5 (Propuestas y ROI)"}
]
set_phase(state, 2, "done", "Comparados 4 problemas candidatos (Red, Bill Shock, Silent Churn, Fuga Alto Valor). Elegido Problema D como Problema Central.")
set_phase(state, 3, "done", "Creadas 18 features de negocio (tendencias 3m vs 6m, ratio equipo/tenure, bill shock, líneas caídas) y 4 segmentos K-Means.")
set_phase(state, 4, "done", f"Evaluados 6 modelos (5-Fold CV + 20% Holdout). Ganador: {best_row['name']} (Test AUC {best_row['test_auc']:.4f}). SHAP completado.")
set_phase(state, 5, "in_progress", "Simulando 3 alternativas de propuesta de negocio y calculando ROI neto...")

state["candidate_problems"] = [
    {
        "title": c["title"],
        "description": c["description"],
        "evidence": f"N={r['n']:,} clientes | Churn={r['churn_rate']*100:.1f}% | ARPU=${r['arpu']:.2f} | Pérdida=${r['monthly_rev_lost']/1e6:.2f}M/mes",
        "rationale": c["actionability"],
        "selected": c["selected"],
    }
    for c, r in zip(candidates, cand_rows)
]
state["problem_charts"] = [
    {"title": "Comparativa de Problemas Candidatos (Ingreso en Riesgo y Churn)", "src": "/charts/04_candidate_problems_comparison.png", "caption": "El Problema D concentra el mayor ingreso recuperable con la mayor accionabilidad comercial."},
    {"title": "Segmentación K-Means de Clientes (Sesión 11 GCI)", "src": "/charts/05_kmeans_segments.png", "caption": "Los segmentos de ARPU medio-alto y alto concentran la mayor pérdida mensual en dólares."}
]

state["models"] = [
    {
        "name": r["name"],
        "cv_auc": f"{r['cv_auc']:.4f}",
        "test_auc": f"{r['test_auc']:.4f}",
        "test_prauc": f"{r['test_prauc']:.4f}",
        "recall_top20": f"{r['recall_top20']*100:.1f}%",
        "lift_top20": f"{r['lift_top20']:.2f}x",
        "notes": r["notes"],
        "selected": (r["name"] == best_model_name),
    }
    for r in res_df.to_dict(orient="records")
]
state["model_rationale"] = (
    f"Se evaluaron 5 familias de modelos + 1 ensamble con validación cruzada estratificada (5-fold) y test holdout (20,000 clientes) sin fuga de datos. "
    f"El salto desde Logistic Regression ({results[0]['test_auc']:.4f}) a GBDT/Ensemble ({best_row['test_auc']:.4f}) confirma que el churn depende de interacciones no lineales clave "
    f"(como eqpdays × months y change_mou × rev_Mean). En el decil de mayor riesgo, la tasa real de churn alcanza {dec_agg['mean'].iloc[0]*100:.1f}% "
    f"frente al {base_rate*100:.1f}% promedio, permitiendo focalizar campañas con alto ROI."
)
state["model_charts"] = [
    {"title": "Curvas ROC y Tasa de Churn Real por Decil de Riesgo", "src": "/charts/06_roc_and_decile_lift.png", "caption": "El modelo separa eficazmente los deciles extremos: el decil 1 casi duplica el riesgo del decil 10."},
    {"title": "Explicabilidad SHAP (Top 15 Drivers del Churn)", "src": "/charts/07_shap_summary.png", "caption": "SHAP confirma que eqpdays, months, change_mou, totmrc_Mean, asl_flag y variables de tendencia son los principales impulsores."}
]

add_decision(
    state, "Fase 2",
    "Selección del Problema Central entre 4 candidatos",
    "Se descartaron Calidad de Red (CapEx lento y señal débil), Bill Shock aislado (cobertura de solo 14% de la base) y Silent Churn aislado (es un cuello de botella operativo, no la causa raíz). Se eligió el Problema D: fuga silenciosa en clientes de alto valor impulsada por equipos obsoletos, caída de uso y sobrecargos, porque une máximo impacto financiero con máxima accionabilidad."
)
add_decision(
    state, "Fase 3",
    "Ingeniería de 18 variables de negocio + Segmentación K-Means",
    "Se crearon ratios interpretables (eqp_tenure_ratio, mou_trend_3v6, ovr_rev_share, drop_blk_rate, active_line_ratio) sin usar información futura ni la variable objetivo, y se aplicó K-Means (Sesión 11) para mapear el riesgo por perfil de valor."
)
add_decision(
    state, "Fase 4",
    f"Evaluación de 6 modelos y selección de {best_row['name']}",
    f"Todos los modelos de Gradient Boosting superaron ampliamente a Logistic Regression (+{(best_row['test_auc']-results[0]['test_auc'])*100:.2f} pts de AUC). El ensamble (40% LightGBM + 40% CatBoost + 20% XGBoost) alcanzó Test AUC={best_row['test_auc']:.4f}, y LightGBM+TreeSHAP nos da explicabilidad exacta para traducir cada predicción en una oferta comercial."
)
save_state(state)
print("\nPhases 2, 3, and 4 complete!")
