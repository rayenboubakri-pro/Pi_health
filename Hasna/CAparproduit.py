# =============================================================
# STREAMLIT APP — ML Parapharmacie V3
# Prédiction CA mensuel par produit
# =============================================================
import streamlit as st
import pyodbc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import Ridge, Lasso, ElasticNet, LinearRegression, RidgeCV
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.decomposition import PCA

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title=" Prédiction CA",
    page_icon="💊",
    layout="wide",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.4rem; }
    .stTabs [data-baseweb="tab"] { font-size: 15px; font-weight: 600; }
    section[data-testid="stSidebar"] { min-width: 260px; }
    .metric-box {
        background: #f0f4ff;
        border-left: 4px solid #3498db;
        border-radius: 8px;
        padding: 10px 16px;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

st.title("💊  Prédiction du CA mensuel par produit")
st.markdown("---")

# ─────────────────────────────────────────────
# SQL CONNECTION
# ─────────────────────────────────────────────
class SQLServerConnection:
    def __init__(self):
        self.server = 'RAYEN_BOUBAKRI'
        self.port = 1433
        self.database = 'DW_PI'
        self.username = 'talend'
        self.password = 'talend'
        self.connection_string = (
            f"DRIVER={{ODBC Driver 17 for SQL Server}};"
            f"SERVER={self.server},{self.port};"
            f"DATABASE={self.database};"
            f"UID={self.username};"
            f"PWD={self.password};"
            f"Encrypt=no;"
            f"TrustServerCertificate=yes;"
        )

    def get_connection(self):
        return pyodbc.connect(self.connection_string)

    def execute_query(self, query):
        try:
            conn = self.get_connection()
            df = pd.read_sql(query, conn)
            conn.close()
            return df
        except Exception as e:
            st.warning(f"Erreur requête: {str(e)[:300]}")
            return pd.DataFrame()

db = SQLServerConnection()

# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
QUERY = """
SELECT
    fv.TotalTtc, fv.Quantity, fv.DiscountPourcentage,
    fv.fk_product, fv.fk_clients, fv.fk_document,
    p.Label AS ProductLabel,
    b.BrandName, c.CategoryName,
    TRY_CAST(LEFT(CAST(fv.fk_date AS VARCHAR(8)), 4) AS INT) AS [Year],
    TRY_CAST(SUBSTRING(CAST(fv.fk_date AS VARCHAR(8)), 5, 2) AS INT) AS [Month]
FROM Fact_Vente fv
LEFT JOIN DimProducts p ON fv.fk_product = p.Id
LEFT JOIN DimProductBrands b ON TRY_CAST(p.Brand_Id AS INT) = b.Id
LEFT JOIN DimProductCategories c ON TRY_CAST(p.Category_Id AS INT) = c.Id
WHERE fv.TotalTtc IS NOT NULL
  AND TRY_CAST(LEFT(CAST(fv.fk_date AS VARCHAR(8)), 4) AS INT) IS NOT NULL
  AND TRY_CAST(SUBSTRING(CAST(fv.fk_date AS VARCHAR(8)), 5, 2) AS INT) BETWEEN 1 AND 12
"""

@st.cache_data(show_spinner="📥 Chargement des données SQL Server…")
def load_data():
    return db.execute_query(QUERY)

@st.cache_data(show_spinner="⚙️ Agrégation & Feature Engineering…")
def prepare_data(_df_raw):
    df = _df_raw.groupby(
        ["Year", "Month", "fk_product", "BrandName", "CategoryName"], as_index=False
    ).agg(
        CA_mensuel      =("TotalTtc",             "sum"),
        Quantity        =("Quantity",              "sum"),
        Discount        =("DiscountPourcentage",   "mean"),
        nb_clients      =("fk_clients",            "nunique"),
        nb_transactions =("fk_document",           "count"),
    )

    le_brand = LabelEncoder()
    le_cat   = LabelEncoder()
    df["brand_enc"] = le_brand.fit_transform(df["BrandName"].fillna("INCONNU"))
    df["cat_enc"]   = le_cat.fit_transform(df["CategoryName"].fillna("INCONNUE"))

    df["sin_month"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["cos_month"] = np.cos(2 * np.pi * df["Month"] / 12)
    df["trimestre"] = ((df["Month"] - 1) // 3) + 1

    df = df.sort_values(["fk_product", "Year", "Month"]).reset_index(drop=True)
    df["lag_1"] = df.groupby("fk_product")["CA_mensuel"].shift(1)
    df["lag_2"] = df.groupby("fk_product")["CA_mensuel"].shift(2)
    df["rolling_mean_2"] = (
        df.groupby("fk_product")["CA_mensuel"]
        .transform(lambda x: x.shift(1).rolling(2, min_periods=1).mean())
    )
    df["trend"] = df.groupby("fk_product").cumcount()

    df_model = df.dropna(subset=["lag_1"]).copy()
    df_model["lag_2"]          = df_model["lag_2"].fillna(df_model["lag_1"])
    df_model["rolling_mean_2"] = df_model["rolling_mean_2"].fillna(df_model["lag_1"])

    return df, df_model, le_brand, le_cat

FEATURES = [
    "lag_1", "lag_2", "rolling_mean_2",
    "Quantity", "nb_clients", "nb_transactions", "Discount",
    "sin_month", "cos_month", "trimestre", "trend",
    "brand_enc", "cat_enc",
]

# ─────────────────────────────────────────────
# MODEL EVALUATION
# ─────────────────────────────────────────────
@st.cache_data(show_spinner="🤖 Évaluation des modèles (KFold-5)…")
def evaluate_all_models(_X, _y):
    cv = KFold(n_splits=5, shuffle=False)

    def evaluate(model, name):
        mae  = -cross_val_score(model, _X, _y, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
        rmse = np.sqrt(-cross_val_score(model, _X, _y, cv=cv, scoring="neg_mean_squared_error", n_jobs=-1))
        r2   = cross_val_score(model, _X, _y, cv=cv, scoring="r2", n_jobs=-1)
        return {
            "Modèle":   name,
            "MAE":      round(mae.mean(),  1),
            "MAE_std":  round(mae.std(),   1),
            "RMSE":     round(rmse.mean(), 1),
            "R²":       round(r2.mean(),   3),
            "R²_std":   round(r2.std(),    3),
        }

    models = {
        "Linear Regression": Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]),
        "Ridge":             Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=10))]),
        "Lasso":             Pipeline([("sc", StandardScaler()), ("m", Lasso(alpha=1, max_iter=10000))]),
        "ElasticNet":        Pipeline([("sc", StandardScaler()), ("m", ElasticNet(alpha=1, l1_ratio=0.5, max_iter=10000))]),
        "Random Forest":     Pipeline([("sc", StandardScaler()), ("m", RandomForestRegressor(
                                 n_estimators=100, max_depth=3, max_features="sqrt",
                                 min_samples_leaf=3, random_state=42, n_jobs=-1))]),
        "XGBoost":           Pipeline([("sc", StandardScaler()), ("m", XGBRegressor(
                                 n_estimators=50, max_depth=2, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8,
                                 random_state=42, verbosity=0))]),
    }

    results = [evaluate(m, n) for n, m in models.items()]
    return pd.DataFrame(results).sort_values("R²", ascending=False)

@st.cache_data(show_spinner="🔧 Optimisation Ridge (RidgeCV)…")
def optimize_ridge(_X, _y):
    alphas = [0.01, 0.1, 1, 5, 10, 50, 100, 200, 500]
    pipe = Pipeline([("sc", StandardScaler()), ("m", RidgeCV(alphas=alphas, cv=5, scoring="r2"))])
    pipe.fit(_X, _y)
    best_alpha = pipe.named_steps["m"].alpha_
    best_score = pipe.named_steps["m"].best_score_
    return best_alpha, best_score

@st.cache_data(show_spinner="🏋️ Entraînement final…")
def train_final(_X, _y, best_alpha):
    model = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=best_alpha))])
    model.fit(_X, _y)
    y_pred = model.predict(_X)
    return model, y_pred

# ─────────────────────────────────────────────
# LOAD & RUN
# ─────────────────────────────────────────────
with st.spinner("Connexion à SQL Server…"):
    df_raw = load_data()

if df_raw.empty:
    st.error("❌ Impossible de charger les données. Vérifiez la connexion SQL Server.")
    st.stop()

df, df_model, le_brand, le_cat = prepare_data(df_raw)
X = df_model[FEATURES].copy()
y = df_model["CA_mensuel"].copy()

df_results = evaluate_all_models(X, y)
best_alpha, best_cv_score = optimize_ridge(X, y)
best_model, y_pred_train = train_final(X, y, best_alpha)

r2_train  = r2_score(y, y_pred_train)
mae_train = mean_absolute_error(y, y_pred_train)
residuals = y - y_pred_train

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.title("⚙️ Paramètres")
top_n_prod = st.sidebar.slider("Top N produits (prédictions)", 5, 30, 15)
top_n_cat  = st.sidebar.slider("Top N catégories",             3, 20, 10)
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Données chargées**")
st.sidebar.metric("Lignes brutes",     f"{df_raw.shape[0]:,}")
st.sidebar.metric("Lignes modèle",     f"{df_model.shape[0]:,}")
st.sidebar.metric("Produits distincts",f"{df_model['fk_product'].nunique():,}")
st.sidebar.metric("Catégories",        f"{df_model['CategoryName'].nunique():,}")

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def bar_colors(series, best_is_max=True):
    best = series.max() if best_is_max else series.min()
    return ["#2ecc71" if v == best else "#3498db" for v in series]

LINEAR_MODELS   = ["Linear Regression", "Ridge", "Lasso", "ElasticNet"]
ENSEMBLE_MODELS = ["Random Forest", "XGBoost"]

df_linear   = df_results[df_results["Modèle"].isin(LINEAR_MODELS)]
df_ensemble = df_results[df_results["Modèle"].isin(ENSEMBLE_MODELS)]

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📐 Modèles Linéaires",
    "🌲 Modèles Ensemble",
    "⚖️ Comparaison Globale",
    "🔮 Prédictions",
])


# ══════════════════════════════════════════════════════════════
# TAB 1 — MODÈLES LINÉAIRES
# ══════════════════════════════════════════════════════════════
with tab1:
    st.header("📐 Modèles Linéaires : Linear, Ridge, Lasso, ElasticNet")

    # ── Section 1 : Diagnostic des données ──────────────────
    st.subheader("§1 — Diagnostic : Distribution des mois par produit")
    mois_par_produit = df.groupby("fk_product")["Month"].count().sort_values(ascending=False)
    col1, col2, col3 = st.columns(3)
    col1.metric("Produits ≥ 4 mois", int((mois_par_produit >= 4).sum()))
    col2.metric("Produits ≥ 3 mois", int((mois_par_produit >= 3).sum()))
    col3.metric("Produits ≥ 2 mois", int((mois_par_produit >= 2).sum()))

    fig, ax = plt.subplots(figsize=(8, 3.5))
    mois_par_produit.value_counts().sort_index().plot(kind="bar", ax=ax, color="#3498db", alpha=0.85)
    ax.axvline(x=2.5, color="red", linestyle="--", linewidth=1.5, label="Seuil lag_3 (besoin 4 mois)")
    ax.set_title("Nombre de mois de données par produit", fontweight="bold")
    ax.set_xlabel("Nombre de mois"); ax.set_ylabel("Nombre de produits")
    ax.legend(); ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Section 2 : Feature Engineering ─────────────────────
    st.subheader("§2 — Feature Engineering")
    feat_info = pd.DataFrame({
        "Feature":      FEATURES,
        "Description":  [
            "CA du mois précédent (feature principale)",
            "CA d'il y a 2 mois",
            "Moyenne glissante 2 mois",
            "Quantité vendue ce mois",
            "Nombre de clients uniques",
            "Volume de transactions",
            "Taux de remise moyen",
            "Saisonnalité (sinus du mois)",
            "Saisonnalité (cosinus du mois)",
            "Trimestre",
            "Tendance temporelle",
            "Marque (encodée)",
            "Catégorie (encodée)",
        ]
    })
    st.dataframe(feat_info, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Section 3 : Optimisation Ridge ───────────────────────
    st.subheader("§3 — Optimisation Ridge (RidgeCV)")
    c1, c2 = st.columns(2)
    c1.metric("Meilleur alpha Ridge", best_alpha)
    c2.metric("R² retenu (5-Fold CV)", f"{best_cv_score:.3f}")

    alphas_tested = [0.01, 0.1, 1, 5, 10, 50, 100, 200, 500]
    cv = KFold(n_splits=5, shuffle=False)
    r2_by_alpha = []
    for a in alphas_tested:
        sc = cross_val_score(
            Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=a))]),
            X, y, cv=cv, scoring="r2", n_jobs=-1
        )
        r2_by_alpha.append(sc.mean())

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(alphas_tested, r2_by_alpha, marker="o", color="#9b59b6", linewidth=2)
    ax.axvline(best_alpha, color="red", linestyle="--", label=f"Best α = {best_alpha}")
    ax.set_xscale("log"); ax.set_xlabel("Alpha (log scale)"); ax.set_ylabel("R² moyen (CV-5)")
    ax.set_title("RidgeCV — R² selon alpha", fontweight="bold")
    ax.legend(); ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Section 4 : Résultats modèles linéaires ──────────────
    st.subheader("§4 — Performances (KFold-5 temporel)")
    st.dataframe(df_linear[["Modèle","R²","R²_std","MAE","MAE_std","RMSE"]].reset_index(drop=True),
                 use_container_width=True, hide_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Modèles Linéaires — KFold-5", fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.barh(df_linear["Modèle"], df_linear["R²"], xerr=df_linear["R²_std"],
            color=bar_colors(df_linear["R²"]), alpha=0.85, capsize=4)
    ax.axvline(0, color="red", linestyle="--", lw=0.8)
    ax.set_title("R² ↑"); ax.set_xlabel("R²")
    for i, (v, e) in enumerate(zip(df_linear["R²"], df_linear["R²_std"])):
        ax.text(max(v, 0) + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
    ax.spines[["top","right"]].set_visible(False)

    ax = axes[1]
    ax.barh(df_linear["Modèle"], df_linear["MAE"], xerr=df_linear["MAE_std"],
            color=bar_colors(df_linear["MAE"], False), alpha=0.85, capsize=4)
    ax.set_title("MAE (DT) ↓"); ax.set_xlabel("MAE (DT)")
    for i, v in enumerate(df_linear["MAE"]):
        ax.text(v + 1, i, f"{v:.0f} DT", va="center", fontsize=9)
    ax.spines[["top","right"]].set_visible(False)

    ax = axes[2]
    ax.barh(df_linear["Modèle"], df_linear["RMSE"],
            color=bar_colors(df_linear["RMSE"], False), alpha=0.85)
    ax.set_title("RMSE (DT) ↓"); ax.set_xlabel("RMSE (DT)")
    for i, v in enumerate(df_linear["RMSE"]):
        ax.text(v + 1, i, f"{v:.0f} DT", va="center", fontsize=9)
    ax.spines[["top","right"]].set_visible(False)

    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Section 5 : Résidus Ridge ────────────────────────────
    st.subheader(f"§5 — Analyse résidus — Ridge (α={best_alpha})")
    c1, c2 = st.columns(2)
    c1.metric("R² (train)", f"{r2_train:.3f}")
    c2.metric("MAE (train)", f"{mae_train:.1f} DT")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Ridge (α={best_alpha}) — Analyse des résidus", fontsize=12, fontweight="bold")

    axes[0].scatter(y, y_pred_train, alpha=0.45, color="#3498db", edgecolors="white", s=40)
    lims = [min(y.min(), y_pred_train.min()), max(y.max(), y_pred_train.max())]
    axes[0].plot(lims, lims, "r--", lw=1.5, label="Prédiction parfaite")
    axes[0].set_xlabel("CA réel (DT)"); axes[0].set_ylabel("CA prédit (DT)")
    axes[0].set_title("Réel vs Prédit")
    axes[0].text(0.05, 0.95, f"R²={r2_train:.3f}\nMAE={mae_train:.0f} DT",
                 transform=axes[0].transAxes, va="top",
                 bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    axes[0].legend(); axes[0].spines[["top","right"]].set_visible(False)

    axes[1].scatter(y_pred_train, residuals, alpha=0.45, color="#e74c3c", edgecolors="white", s=40)
    axes[1].axhline(0, color="black", linestyle="--", lw=1)
    axes[1].set_xlabel("CA prédit (DT)"); axes[1].set_ylabel("Résidu (DT)")
    axes[1].set_title("Résidus\n(idéal : nuage autour de 0)")
    axes[1].spines[["top","right"]].set_visible(False)

    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Section 6 : Importance des variables ─────────────────
    st.subheader("§6 — Importance des variables (coefficients Ridge)")
    coef = pd.Series(best_model.named_steps["m"].coef_, index=FEATURES).sort_values(key=abs, ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors_coef = ["#2ecc71" if v > 0 else "#e74c3c" for v in coef]
    coef.plot(kind="barh", ax=ax, color=colors_coef, alpha=0.85)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Coefficients Ridge — Impact sur le CA", fontsize=12, fontweight="bold")
    ax.set_xlabel("Coefficient (vert = hausse CA, rouge = baisse CA)")
    for i, (name, val) in enumerate(coef.items()):
        ax.text(val + (20 if val >= 0 else -20), i, f"{val:+.0f}",
                va="center", ha="left" if val >= 0 else "right", fontsize=8)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.info("**Interprétation :** `lag_1` fort → le CA du mois précédent prédit très bien le suivant. `Quantity` fort → le volume vendu est un signal clair du CA. `cat_enc/brand_enc` → certaines catégories/marques génèrent plus de CA.")


# ══════════════════════════════════════════════════════════════
# TAB 2 — MODÈLES ENSEMBLE
# ══════════════════════════════════════════════════════════════
with tab2:
    st.header("🌲 Modèles Ensemble : Random Forest & XGBoost")

    # ── Section 1 : Configuration des modèles ────────────────
    st.subheader("§1 — Configuration des modèles")
    config_df = pd.DataFrame({
        "Modèle":      ["Random Forest",                                             "XGBoost"],
        "n_estimators":["100",                                                       "50"],
        "max_depth":   ["3",                                                         "2"],
        "Autres":      ["max_features=sqrt, min_samples_leaf=3, random_state=42",    "lr=0.05, subsample=0.8, colsample=0.8"],
    })
    st.dataframe(config_df, use_container_width=True, hide_index=True)
    st.markdown("---")

    # ── Section 2 : Résultats ensemble ───────────────────────
    st.subheader("§2 — Performances (KFold-5 temporel)")

    c1, c2, c3 = st.columns(3)
    for i, (_, row) in enumerate(df_ensemble.iterrows()):
        col = [c1, c2, c3][i % 3]
        with col:
            st.markdown(f"**{row['Modèle']}**")
            st.metric("R²",   f"{row['R²']:.3f}  (±{row['R²_std']:.3f})")
            st.metric("MAE",  f"{row['MAE']:.1f} DT  (±{row['MAE_std']:.1f})")
            st.metric("RMSE", f"{row['RMSE']:.1f} DT")
            st.markdown("")

    st.dataframe(df_ensemble[["Modèle","R²","R²_std","MAE","MAE_std","RMSE"]].reset_index(drop=True),
                 use_container_width=True, hide_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Modèles Ensemble — KFold-5", fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.barh(df_ensemble["Modèle"], df_ensemble["R²"], xerr=df_ensemble["R²_std"],
            color=bar_colors(df_ensemble["R²"]), alpha=0.85, capsize=4)
    ax.axvline(0, color="red", linestyle="--", lw=0.8)
    ax.set_title("R² ↑"); ax.set_xlabel("R²")
    for i, v in enumerate(df_ensemble["R²"]):
        ax.text(max(v, 0) + 0.01, i, f"{v:.3f}", va="center", fontsize=10)
    ax.spines[["top","right"]].set_visible(False)

    ax = axes[1]
    ax.barh(df_ensemble["Modèle"], df_ensemble["MAE"], xerr=df_ensemble["MAE_std"],
            color=bar_colors(df_ensemble["MAE"], False), alpha=0.85, capsize=4)
    ax.set_title("MAE (DT) ↓"); ax.set_xlabel("MAE (DT)")
    for i, v in enumerate(df_ensemble["MAE"]):
        ax.text(v + 1, i, f"{v:.0f} DT", va="center", fontsize=10)
    ax.spines[["top","right"]].set_visible(False)

    ax = axes[2]
    ax.barh(df_ensemble["Modèle"], df_ensemble["RMSE"],
            color=bar_colors(df_ensemble["RMSE"], False), alpha=0.85)
    ax.set_title("RMSE (DT) ↓"); ax.set_xlabel("RMSE (DT)")
    for i, v in enumerate(df_ensemble["RMSE"]):
        ax.text(v + 1, i, f"{v:.0f} DT", va="center", fontsize=10)
    ax.spines[["top","right"]].set_visible(False)

    plt.tight_layout(); st.pyplot(fig); plt.close()
    st.markdown("---")

    # ── Section 3 : Feature importance RF ────────────────────
    st.subheader("§3 — Feature Importance — Random Forest")
    rf_pipe = Pipeline([
        ("sc", StandardScaler()),
        ("m", RandomForestRegressor(n_estimators=100, max_depth=3, max_features="sqrt",
                                    min_samples_leaf=3, random_state=42, n_jobs=-1))
    ])
    rf_pipe.fit(X, y)
    rf_imp = pd.Series(rf_pipe.named_steps["m"].feature_importances_, index=FEATURES).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors_rf = ["#27ae60" if v > rf_imp.median() else "#3498db" for v in rf_imp]
    rf_imp.plot(kind="barh", ax=ax, color=colors_rf, alpha=0.85)
    ax.set_title("Random Forest — Feature Importance", fontsize=12, fontweight="bold")
    ax.set_xlabel("Importance (Gini impurity)")
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Section 4 : Résidus RF vs XGBoost ────────────────────
    st.subheader("§4 — Résidus : Random Forest vs XGBoost")
    xgb_pipe = Pipeline([
        ("sc", StandardScaler()),
        ("m", XGBRegressor(n_estimators=50, max_depth=2, learning_rate=0.05,
                           subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0))
    ])
    xgb_pipe.fit(X, y)
    y_rf  = rf_pipe.predict(X)
    y_xgb = xgb_pipe.predict(X)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, (y_p, name, col) in zip(axes, [
        (y_rf,  f"Random Forest  R²={r2_score(y, y_rf):.3f}",  "#1D9E75"),
        (y_xgb, f"XGBoost        R²={r2_score(y, y_xgb):.3f}", "#EF9F27"),
    ]):
        ax.scatter(y_p, y - y_p, alpha=0.45, color=col, edgecolors="white", s=40)
        ax.axhline(0, color="black", linestyle="--", lw=1)
        ax.set_xlabel("CA prédit (DT)"); ax.set_ylabel("Résidu (DT)")
        ax.set_title(name); ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); st.pyplot(fig); plt.close()


# ══════════════════════════════════════════════════════════════
# TAB 3 — COMPARAISON GLOBALE
# ══════════════════════════════════════════════════════════════
with tab3:
    st.header("⚖️ Comparaison Globale — Tous les modèles")

    # ── KPIs meilleur modèle ──────────────────────────────────
    best_row = df_results.iloc[0]
    st.subheader("§1 — Meilleur modèle identifié")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🏆 Modèle", best_row["Modèle"])
    c2.metric("R²",        f"{best_row['R²']:.3f}  (±{best_row['R²_std']:.3f})")
    c3.metric("MAE",       f"{best_row['MAE']:.1f} DT  (±{best_row['MAE_std']:.1f})")
    c4.metric("RMSE",      f"{best_row['RMSE']:.1f} DT")

    # Couleur interprétation R²
    r2_val = best_row["R²"]
    if r2_val > 0.7:
        st.success(f"✅ R²={r2_val:.2f} → **BON modèle**, fiable pour les décisions.")
    elif r2_val > 0.4:
        st.warning(f"⚠️ R²={r2_val:.2f} → **Modèle acceptable**. Tendances fiables, valeurs exactes à prendre avec précaution.")
    elif r2_val > 0:
        st.warning(f"⚠️ R²={r2_val:.2f} → **Modèle limité**. Manque de données. À utiliser pour les tendances.")
    else:
        st.error(f"❌ R²={r2_val:.2f} → **Modèle insuffisant**. Besoin de plus de données.")

    st.markdown("---")

    # ── Tableau complet ───────────────────────────────────────
    st.subheader("§2 — Tableau de comparaison — Tous les modèles")
    df_display = df_results.reset_index(drop=True).copy()
    df_display.index = df_display.index + 1
    st.dataframe(df_display[["Modèle","R²","R²_std","MAE","MAE_std","RMSE"]], use_container_width=True)

    st.markdown("---")

    # ── Graphiques comparatifs ────────────────────────────────
    st.subheader("§3 — Visualisation comparative — R², MAE, RMSE")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Comparaison tous modèles — KFold-5 temporel", fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.barh(df_results["Modèle"], df_results["R²"], xerr=df_results["R²_std"],
            color=bar_colors(df_results["R²"]), alpha=0.85, capsize=4)
    ax.axvline(0, color="red", linestyle="--", lw=0.8)
    ax.set_title("R² (↑ meilleur)"); ax.set_xlabel("R²")
    for i, (v, e) in enumerate(zip(df_results["R²"], df_results["R²_std"])):
        ax.text(max(v, 0) + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
    ax.spines[["top","right"]].set_visible(False)

    ax = axes[1]
    ax.barh(df_results["Modèle"], df_results["MAE"], xerr=df_results["MAE_std"],
            color=bar_colors(df_results["MAE"], False), alpha=0.85, capsize=4)
    ax.set_title("MAE en DT (↓ meilleur)"); ax.set_xlabel("MAE (DT)")
    for i, v in enumerate(df_results["MAE"]):
        ax.text(v + 1, i, f"{v:.0f} DT", va="center", fontsize=9)
    ax.spines[["top","right"]].set_visible(False)

    ax = axes[2]
    ax.barh(df_results["Modèle"], df_results["RMSE"],
            color=bar_colors(df_results["RMSE"], False), alpha=0.85)
    ax.set_title("RMSE en DT (↓ meilleur)"); ax.set_xlabel("RMSE (DT)")
    for i, v in enumerate(df_results["RMSE"]):
        ax.text(v + 1, i, f"{v:.0f} DT", va="center", fontsize=9)
    ax.spines[["top","right"]].set_visible(False)

    plt.tight_layout(); st.pyplot(fig); plt.close()
    st.markdown("---")

    # ── Scatter comparatif Réel vs Prédit ─────────────────────
    st.subheader("§4 — Réel vs Prédit — Comparaison visuelle")

    all_pipe_map = {
        "Linear Regression": Pipeline([("sc", StandardScaler()), ("m", LinearRegression())]),
        "Ridge":             Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=10))]),
        "Lasso":             Pipeline([("sc", StandardScaler()), ("m", Lasso(alpha=1, max_iter=10000))]),
        "ElasticNet":        Pipeline([("sc", StandardScaler()), ("m", ElasticNet(alpha=1, l1_ratio=0.5, max_iter=10000))]),
        "Random Forest":     Pipeline([("sc", StandardScaler()), ("m", RandomForestRegressor(
                                 n_estimators=100, max_depth=3, max_features="sqrt",
                                 min_samples_leaf=3, random_state=42, n_jobs=-1))]),
        "XGBoost":           Pipeline([("sc", StandardScaler()), ("m", XGBRegressor(
                                 n_estimators=50, max_depth=2, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8,
                                 random_state=42, verbosity=0))]),
    }

    n_mod = len(all_pipe_map)
    ncols = 3
    nrows = (n_mod + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows))
    axes_flat = axes.flatten()
    colors_mod = ["#3498db","#9b59b6","#e67e22","#1abc9c","#1D9E75","#EF9F27"]

    for i, (name, pipe) in enumerate(all_pipe_map.items()):
        pipe.fit(X, y)
        yp = pipe.predict(X)
        r2 = r2_score(y, yp)
        ax = axes_flat[i]
        ax.scatter(y, yp, alpha=0.4, color=colors_mod[i], edgecolors="white", s=30)
        lims = [min(y.min(), yp.min()), max(y.max(), yp.max())]
        ax.plot(lims, lims, "r--", lw=1.3)
        ax.set_title(f"{name}\nR²={r2:.3f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Réel (DT)"); ax.set_ylabel("Prédit (DT)")
        ax.spines[["top","right"]].set_visible(False)

    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    plt.tight_layout(); st.pyplot(fig); plt.close()
    st.markdown("---")

    # ── Récapitulatif final ───────────────────────────────────
    st.subheader("§5 — Récapitulatif & Recommandations")
    st.markdown(f"""
| | Valeur |
|---|---|
| **Meilleur modèle** | {best_row["Modèle"]} |
| **MAE**  | {best_row["MAE"]:.1f} DT  (±{best_row["MAE_std"]:.1f}) |
| **RMSE** | {best_row["RMSE"]:.1f} DT |
| **R²**   | {best_row["R²"]:.3f}       (±{best_row["R²_std"]:.3f}) |
| **Observations** | {df_model.shape[0]:,} lignes |
""")

    st.warning(f"""
**⚠️ Contraintes actuelles :**
- {df_model.shape[0]} observations disponibles (idéal : 200+)
- Historique limité → pas de vraie saisonnalité capturée
- Discount souvent constant → variable peu discriminante
""")
    st.info("""
**🎯 Actions recommandées :**
1. Accumuler les données (chaque mois supplémentaire aide)
2. Intégrer `Fact_Achat` (stock disponible) comme feature
3. Lancer la Segmentation RFM clients
4. Détecter les anomalies achats avec Isolation Forest
""")


# ══════════════════════════════════════════════════════════════
# TAB 4 — PRÉDICTIONS
# ══════════════════════════════════════════════════════════════
with tab4:
    st.header("🔮 Prédictions — Mois suivant")

    # ── Calcul prédictions ────────────────────────────────────
    last = (
        df_model.sort_values(["fk_product","Year","Month"])
        .groupby("fk_product").last().reset_index()
    )
    next_month_num = last["Month"] + 1
    next_year = last["Year"].copy()
    next_year[next_month_num > 12] += 1
    next_month_num[next_month_num > 12] = 1

    X_next = pd.DataFrame({
        "lag_1"          : last["CA_mensuel"],
        "lag_2"          : last["lag_1"],
        "rolling_mean_2" : (last["CA_mensuel"] + last["lag_1"]) / 2,
        "Quantity"       : last["Quantity"],
        "nb_clients"     : last["nb_clients"],
        "nb_transactions": last["nb_transactions"],
        "Discount"       : last["Discount"],
        "sin_month"      : np.sin(2 * np.pi * next_month_num / 12),
        "cos_month"      : np.cos(2 * np.pi * next_month_num / 12),
        "trimestre"      : ((next_month_num - 1) // 3) + 1,
        "trend"          : last["trend"] + 1,
        "brand_enc"      : last["brand_enc"],
        "cat_enc"        : last["cat_enc"],
    })

    preds_next = best_model.predict(X_next)

    df_pred = pd.DataFrame({
        "Produit"    : last["fk_product"],
        "Catégorie"  : last["CategoryName"],
        "Marque"     : last["BrandName"],
        "CA_dernier" : last["CA_mensuel"].round(0),
        "CA_prévu"   : preds_next.round(0),
    })
    df_pred["Évolution_%"] = ((df_pred["CA_prévu"] - df_pred["CA_dernier"]) / df_pred["CA_dernier"] * 100).round(1)
    df_pred = df_pred.sort_values("CA_prévu", ascending=False).reset_index(drop=True)

    # ── KPIs globaux ──────────────────────────────────────────
    st.subheader("§1 — Vue globale")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CA total dernier mois", f"{df_pred['CA_dernier'].sum():,.0f} DT")
    c2.metric("CA total prévu",        f"{df_pred['CA_prévu'].sum():,.0f} DT")
    evo_global = (df_pred['CA_prévu'].sum() - df_pred['CA_dernier'].sum()) / df_pred['CA_dernier'].sum() * 100
    c3.metric("Évolution globale",     f"{evo_global:+.1f}%")
    c4.metric("Produits avec prédiction", len(df_pred))
    st.markdown("---")

    # ── Top produits ──────────────────────────────────────────
    st.subheader(f"§2 — Top {top_n_prod} produits — CA prévu")
    top_prod = df_pred.head(top_n_prod)

    fig, ax = plt.subplots(figsize=(10, max(4, top_n_prod * 0.38)))
    colors_evo = ["#2ecc71" if v >= 0 else "#e74c3c" for v in top_prod["Évolution_%"]]
    bars = ax.barh(top_prod["Produit"].astype(str), top_prod["CA_prévu"],
                   color="#3498db", edgecolor="white", alpha=0.85)
    ax.barh(top_prod["Produit"].astype(str), top_prod["CA_dernier"],
            color="gray", edgecolor="white", alpha=0.35, label="CA dernier mois")
    for i, (bar, row) in enumerate(zip(bars, top_prod.itertuples())):
        ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
                f"{row.CA_prévu:,.0f} DT  ({row._6:+.1f}%)",
                va="center", fontsize=8,
                color="#27ae60" if row._6 >= 0 else "#c0392b",
                fontweight="bold")
    ax.set_xlabel("CA (DT)"); ax.set_title(f"Top {top_n_prod} produits — CA prévu mois suivant", fontweight="bold")
    ax.legend(["CA prévu","CA dernier mois"], fontsize=8)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.dataframe(df_pred.head(top_n_prod)[["Produit","Catégorie","Marque","CA_dernier","CA_prévu","Évolution_%"]],
                 use_container_width=True, hide_index=True)
    st.markdown("---")

    # ── Prédictions par catégorie ─────────────────────────────
    st.subheader(f"§3 — CA prévu par catégorie (Top {top_n_cat})")
    df_cat = df_pred.groupby("Catégorie").agg(
        CA_dernier_total=("CA_dernier","sum"),
        CA_prévu_total  =("CA_prévu",  "sum"),
        nb_produits     =("Produit",   "count"),
    ).reset_index()
    df_cat["Évolution_%"] = ((df_cat["CA_prévu_total"] - df_cat["CA_dernier_total"]) / df_cat["CA_dernier_total"] * 100).round(1)
    df_cat = df_cat.sort_values("CA_prévu_total", ascending=False).head(top_n_cat)

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(df_cat)); w = 0.35
    b1 = ax.bar(x - w/2, df_cat["CA_dernier_total"], w, label="CA dernier mois", color="#3498db", alpha=0.8)
    b2 = ax.bar(x + w/2, df_cat["CA_prévu_total"],   w, label="CA prévu",        color="#2ecc71", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(df_cat["Catégorie"], rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("CA (DT)")
    ax.set_title("CA dernier mois vs CA prévu — par catégorie", fontsize=12, fontweight="bold")
    ax.legend()
    for i, row in df_cat.reset_index(drop=True).iterrows():
        color = "#27ae60" if row["Évolution_%"] >= 0 else "#e74c3c"
        ax.text(i + w/2, row["CA_prévu_total"] + 30, f"{row['Évolution_%']:+.1f}%",
                ha="center", va="bottom", fontsize=8, color=color, fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.dataframe(df_cat[["Catégorie","nb_produits","CA_dernier_total","CA_prévu_total","Évolution_%"]],
                 use_container_width=True, hide_index=True)
    st.markdown("---")

    # ── Distribution des évolutions ───────────────────────────
    st.subheader("§4 — Distribution des évolutions prévues")
    col_l, col_r = st.columns(2)

    with col_l:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(df_pred["Évolution_%"].clip(-100, 100), bins=30,
                color="#3498db", edgecolor="white", alpha=0.85)
        ax.axvline(0, color="red", linestyle="--", lw=1.5, label="0%")
        ax.set_xlabel("Évolution (%)"); ax.set_ylabel("Nombre de produits")
        ax.set_title("Distribution des évolutions CA prévu")
        ax.legend(); ax.spines[["top","right"]].set_visible(False)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col_r:
        hausse = (df_pred["Évolution_%"] > 0).sum()
        baisse = (df_pred["Évolution_%"] < 0).sum()
        stable = (df_pred["Évolution_%"] == 0).sum()
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie([hausse, baisse, stable],
               labels=[f"Hausse ({hausse})", f"Baisse ({baisse})", f"Stable ({stable})"],
               colors=["#2ecc71","#e74c3c","#bdc3c7"],
               autopct="%1.0f%%", startangle=90,
               wedgeprops=dict(edgecolor="white", linewidth=1.5))
        ax.set_title("Produits : Hausse / Baisse / Stable")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Tableau complet ───────────────────────────────────────
    st.subheader("§5 — Tableau complet des prédictions")
    st.dataframe(df_pred[["Produit","Catégorie","Marque","CA_dernier","CA_prévu","Évolution_%"]],
                 use_container_width=True, height=400)