# =============================================================
# STREAMLIT APP — Clustering Produits : GMM vs Hiérarchique
# =============================================================
import streamlit as st
import pyodbc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage

import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Clustering Produits — GMM vs Hiérarchique",
    page_icon="🧬",
    layout="wide",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .stTabs [data-baseweb="tab"] { font-size: 16px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

st.title("🧬 Clustering Produits Concurrentiels — GMM vs Hiérarchique")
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
# LOAD DATA
# ─────────────────────────────────────────────
@st.cache_data(show_spinner="Chargement des données SQL Server…")
def load_data():
    df = db.execute_query("SELECT Prix, Produit_Concurrentiel_Id FROM Fact_Competitive")
    df_prod = db.execute_query("SELECT Id, Nom_produit FROM Produit_Concurrentiel")
    return df, df_prod

@st.cache_data(show_spinner="Calcul des features…")
def build_features(_df, _df_prod):
    df_features = _df.groupby("Produit_Concurrentiel_Id").agg(
        Avg_Price=("Prix", "mean"),
        Nb_Sales=("Prix", "count"),
    ).reset_index()
    df_features = df_features.merge(
        _df_prod, left_on="Produit_Concurrentiel_Id", right_on="Id", how="left"
    )
    X = df_features[["Avg_Price", "Nb_Sales"]]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return df_features, X_scaled, scaler

# ─────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────
@st.cache_data(show_spinner="Entraînement GMM…")
def run_gmm(_X_scaled):
    n_components = range(2, 10)
    bic_scores, aic_scores = [], []
    for k in n_components:
        gmm = GaussianMixture(n_components=k, random_state=42)
        gmm.fit(_X_scaled)
        bic_scores.append(gmm.bic(_X_scaled))
        aic_scores.append(gmm.aic(_X_scaled))

    best_k = list(n_components)[np.argmin(bic_scores)]
    gmm_final = GaussianMixture(n_components=best_k, random_state=42)
    labels = gmm_final.fit_predict(_X_scaled)
    probs = gmm_final.predict_proba(_X_scaled)

    sil = silhouette_score(_X_scaled, labels)
    db_ = davies_bouldin_score(_X_scaled, labels)
    ch  = calinski_harabasz_score(_X_scaled, labels)

    return labels, best_k, bic_scores, aic_scores, list(n_components), sil, db_, ch, probs

@st.cache_data(show_spinner="Entraînement Hiérarchique…")
def run_hc(_X_scaled):
    inertias = []
    K_range = range(2, 10)
    for k in K_range:
        model = AgglomerativeClustering(n_clusters=k)
        lbs = model.fit_predict(_X_scaled)
        centers = np.array([_X_scaled[lbs == i].mean(axis=0) for i in np.unique(lbs)])
        inertia = sum(np.sum((_X_scaled[i] - centers[lbs[i]]) ** 2) for i in range(len(_X_scaled)))
        inertias.append(inertia)

    diffs = np.diff(inertias)
    best_k = list(K_range)[np.argmin(diffs) + 1]

    hc = AgglomerativeClustering(n_clusters=best_k)
    labels = hc.fit_predict(_X_scaled)

    sil = silhouette_score(_X_scaled, labels)
    db_ = davies_bouldin_score(_X_scaled, labels)
    ch  = calinski_harabasz_score(_X_scaled, labels)

    return labels, best_k, inertias, list(K_range), sil, db_, ch

@st.cache_data
def compute_pca(_X_scaled):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(_X_scaled)
    return X_pca, pca.explained_variance_ratio_

# ─────────────────────────────────────────────
# PALETTE HELPER
# ─────────────────────────────────────────────
CLUSTER_COLORS = ["#7F77DD", "#1D9E75", "#EF9F27", "#E75480", "#378ADD", "#9B59B6", "#E74C3C", "#2ECC71"]

def get_palette(n):
    return CLUSTER_COLORS[:n]

# ─────────────────────────────────────────────
# LOAD & RUN
# ─────────────────────────────────────────────
with st.spinner("Connexion à SQL Server…"):
    df_raw, df_prod = load_data()

if df_raw.empty:
    st.error("❌ Impossible de charger les données. Vérifiez la connexion SQL Server.")
    st.stop()

df_features, X_scaled, scaler = build_features(df_raw, df_prod)
gmm_labels, gmm_k, bic_scores, aic_scores, n_comp_range, gmm_sil, gmm_db, gmm_ch, gmm_probs = run_gmm(X_scaled)
hc_labels,  hc_k,  hc_inertias, K_range, hc_sil, hc_db, hc_ch = run_hc(X_scaled)
X_pca, var_ratio = compute_pca(X_scaled)

df_gmm = df_features.copy()
df_gmm["Cluster_GMM"] = gmm_labels
df_gmm["PCA1"] = X_pca[:, 0]
df_gmm["PCA2"] = X_pca[:, 1]

df_hc = df_features.copy()
df_hc["Cluster_HC"] = hc_labels
df_hc["PCA1"] = X_pca[:, 0]
df_hc["PCA2"] = X_pca[:, 1]

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.title("⚙️ Paramètres")
st.sidebar.markdown("### Affichage")
top_n = st.sidebar.slider("Top N produits", 5, 30, 20)
hc_linkage_method = st.sidebar.selectbox("Méthode linkage (dendrogramme)", ["ward", "complete", "average", "single"], index=0)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮 GMM", "🌿 Hiérarchique", "⚖️ Comparaison"])


# ══════════════════════════════════════════════════════════════
# TAB 1 — GMM
# ══════════════════════════════════════════════════════════════
with tab1:
    st.header(f"🔮 Gaussian Mixture Model  (K = {gmm_k})")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clusters (BIC optimal)", gmm_k)
    c2.metric("Silhouette ↑",            f"{gmm_sil:.3f}")
    c3.metric("Davies-Bouldin ↓",        f"{gmm_db:.3f}")
    c4.metric("Calinski-Harabasz ↑",     f"{gmm_ch:.1f}")
    st.markdown("---")

    col_l, col_r = st.columns(2)

    # ── BIC / AIC ──
    with col_l:
        st.subheader("Sélection du modèle — BIC / AIC")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(n_comp_range, bic_scores, marker="o", color="#4a6fa5", label="BIC", linewidth=2)
        ax.plot(n_comp_range, aic_scores, marker="x", color="#EF9F27", label="AIC", linewidth=2)
        ax.axvline(gmm_k, color="red", linestyle="--", label=f"Best K = {gmm_k}")
        ax.set_xlabel("Nombre de clusters"); ax.set_ylabel("Score")
        ax.set_title("GMM — BIC / AIC"); ax.legend()
        ax.spines[["top","right"]].set_visible(False)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── Scatter original space ──
    with col_r:
        st.subheader("Clusters — Espace original (Prix × Ventes)")
        pal_gmm = get_palette(gmm_k)
        fig, ax = plt.subplots(figsize=(6, 4))
        for c in range(gmm_k):
            grp = df_gmm[df_gmm["Cluster_GMM"] == c]
            ax.scatter(grp["Avg_Price"], grp["Nb_Sales"], color=pal_gmm[c], label=f"Cluster {c}",
                       s=60, alpha=0.8, edgecolors="white", lw=0.5)
        ax.set_xlabel("Prix moyen"); ax.set_ylabel("Nb Ventes")
        ax.set_title("GMM Clusters"); ax.legend(fontsize=8)
        ax.spines[["top","right"]].set_visible(False)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    col_l2, col_r2 = st.columns(2)

    # ── PCA ──
    with col_l2:
        st.subheader("Projection PCA 2D")
        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor("#F7F7F5"); ax.set_facecolor("#F0F0ED")
        ax.grid(True, linestyle="--", linewidth=0.5, color="white")
        for c in range(gmm_k):
            grp = df_gmm[df_gmm["Cluster_GMM"] == c]
            ax.scatter(grp["PCA1"], grp["PCA2"], color=pal_gmm[c], label=f"Cluster {c}",
                       s=60, alpha=0.85, edgecolors="white", lw=0.5)
            cx, cy = grp["PCA1"].mean(), grp["PCA2"].mean()
            ax.scatter(cx, cy, color=pal_gmm[c], s=250, marker="*", edgecolors="white", lw=1, zorder=6)
        ax.set_xlabel(f"PC1 — {var_ratio[0]*100:.1f}%")
        ax.set_ylabel(f"PC2 — {var_ratio[1]*100:.1f}%")
        ax.set_title("GMM — PCA 2D"); ax.legend(fontsize=8)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── Heatmap ──
    with col_r2:
        st.subheader("Heatmap — Profil des clusters")
        profile_gmm = df_gmm.groupby("Cluster_GMM")[["Avg_Price","Nb_Sales"]].mean()
        profile_norm = (profile_gmm - profile_gmm.min()) / (profile_gmm.max() - profile_gmm.min())
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(profile_norm, annot=profile_gmm.round(1), fmt=".1f",
                    cmap="YlOrBr", linewidths=0.5, linecolor="white", ax=ax)
        ax.set_title("Profil GMM par cluster")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── Probabilités d'appartenance ──
    st.subheader("🎲 Probabilités d'appartenance (GMM soft clustering)")
    prob_df = pd.DataFrame(gmm_probs, columns=[f"P(Cluster {i})" for i in range(gmm_k)])
    prob_df.insert(0, "Nom_produit", df_gmm["Nom_produit"].values)
    prob_df.insert(1, "Cluster assigné", gmm_labels)
    prob_df[[f"P(Cluster {i})" for i in range(gmm_k)]] = prob_df[[f"P(Cluster {i})" for i in range(gmm_k)]].round(3)
    st.dataframe(prob_df, use_container_width=True, height=300)

    # ── Top produits ──
    st.subheader(f"🏆 Top {top_n} produits par ventes — GMM")
    top_gmm = df_gmm.nlargest(top_n, "Nb_Sales")
    fig, ax = plt.subplots(figsize=(10, max(4, top_n * 0.35)))
    colors = [pal_gmm[c % len(pal_gmm)] for c in top_gmm["Cluster_GMM"]]
    bars = ax.barh(top_gmm["Nom_produit"], top_gmm["Nb_Sales"], color=colors, edgecolor="black")
    for bar, val in zip(bars, top_gmm["Nb_Sales"]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                str(int(val)), va="center", fontsize=8)
    handles = [mpatches.Patch(color=pal_gmm[i], label=f"Cluster {i}") for i in range(gmm_k)]
    ax.legend(handles=handles, fontsize=8)
    ax.set_title(f"Top {top_n} produits les plus vendus — GMM")
    ax.set_xlabel("Nombre de ventes")
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.subheader("📋 Tableau produits — GMM")
    st.dataframe(
        df_gmm[["Nom_produit","Avg_Price","Nb_Sales","Cluster_GMM"]].sort_values("Nb_Sales", ascending=False).reset_index(drop=True).rename(columns={"Avg_Price":"Prix Moyen","Nb_Sales":"Nb Ventes","Cluster_GMM":"Cluster"}),
        use_container_width=True, height=350
    )


# ══════════════════════════════════════════════════════════════
# TAB 2 — HIÉRARCHIQUE
# ══════════════════════════════════════════════════════════════
with tab2:
    st.header(f"🌿 Clustering Hiérarchique  (K = {hc_k})")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clusters (Elbow auto)", hc_k)
    c2.metric("Silhouette ↑",           f"{hc_sil:.3f}")
    c3.metric("Davies-Bouldin ↓",       f"{hc_db:.3f}")
    c4.metric("Calinski-Harabasz ↑",    f"{hc_ch:.1f}")
    st.markdown("---")

    col_l, col_r = st.columns(2)
    pal_hc = get_palette(hc_k)

    # ── Elbow ──
    with col_l:
        st.subheader("Méthode du coude — Elbow")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(K_range, hc_inertias, marker="o", color="#1D9E75", linewidth=2)
        ax.axvline(hc_k, color="red", linestyle="--", label=f"Best K = {hc_k}")
        ax.set_xlabel("Nombre de clusters"); ax.set_ylabel("Inertie approx.")
        ax.set_title("Elbow — Hiérarchique"); ax.legend()
        ax.spines[["top","right"]].set_visible(False)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── Dendrogramme ──
    with col_r:
        st.subheader(f"Dendrogramme (linkage: {hc_linkage_method})")
        try:
            sample_size = min(200, len(X_scaled))
            idx = np.random.choice(len(X_scaled), sample_size, replace=False)
            Z = linkage(X_scaled[idx], method=hc_linkage_method)
            fig, ax = plt.subplots(figsize=(6, 4))
            dendrogram(Z, ax=ax, no_labels=True, color_threshold=0.7*max(Z[:,2]),
                       above_threshold_color="gray")
            ax.set_title(f"Dendrogramme ({sample_size} échantillons)")
            ax.set_xlabel("Produits"); ax.set_ylabel("Distance")
            ax.spines[["top","right"]].set_visible(False)
            fig.tight_layout(); st.pyplot(fig); plt.close()
        except Exception as e:
            st.warning(f"Dendrogramme non disponible : {e}")

    col_l2, col_r2 = st.columns(2)

    # ── PCA ──
    with col_l2:
        st.subheader("Projection PCA 2D")
        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor("#F7F7F5"); ax.set_facecolor("#F0F0ED")
        ax.grid(True, linestyle="--", linewidth=0.5, color="white")
        for c in range(hc_k):
            grp = df_hc[df_hc["Cluster_HC"] == c]
            ax.scatter(grp["PCA1"], grp["PCA2"], color=pal_hc[c], label=f"Cluster {c}",
                       s=60, alpha=0.85, edgecolors="white", lw=0.5)
            cx, cy = grp["PCA1"].mean(), grp["PCA2"].mean()
            ax.scatter(cx, cy, color=pal_hc[c], s=250, marker="*", edgecolors="white", lw=1, zorder=6)
        ax.set_xlabel(f"PC1 — {var_ratio[0]*100:.1f}%")
        ax.set_ylabel(f"PC2 — {var_ratio[1]*100:.1f}%")
        ax.set_title("Hiérarchique — PCA 2D"); ax.legend(fontsize=8)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── Heatmap ──
    with col_r2:
        st.subheader("Heatmap — Profil des clusters")
        profile_hc = df_hc.groupby("Cluster_HC")[["Avg_Price","Nb_Sales"]].mean()
        profile_hc_norm = (profile_hc - profile_hc.min()) / (profile_hc.max() - profile_hc.min())
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(profile_hc_norm, annot=profile_hc.round(1), fmt=".1f",
                    cmap="YlGnBu", linewidths=0.5, linecolor="white", ax=ax)
        ax.set_title("Profil HC par cluster")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── Scatter original space ──
    st.subheader("Clusters — Espace original (Prix × Ventes)")
    fig, ax = plt.subplots(figsize=(10, 4))
    for c in range(hc_k):
        grp = df_hc[df_hc["Cluster_HC"] == c]
        ax.scatter(grp["Avg_Price"], grp["Nb_Sales"], color=pal_hc[c], label=f"Cluster {c}",
                   s=60, alpha=0.8, edgecolors="white", lw=0.5)
    ax.set_xlabel("Prix moyen"); ax.set_ylabel("Nb Ventes")
    ax.set_title("Clustering Hiérarchique — Produits")
    ax.legend(fontsize=8); ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── Top produits ──
    st.subheader(f"🏆 Top {top_n} produits par ventes — Hiérarchique")
    top_hc = df_hc.nlargest(top_n, "Nb_Sales")
    fig, ax = plt.subplots(figsize=(10, max(4, top_n * 0.35)))
    colors_hc = [pal_hc[c % len(pal_hc)] for c in top_hc["Cluster_HC"]]
    bars = ax.barh(top_hc["Nom_produit"], top_hc["Nb_Sales"], color=colors_hc, edgecolor="black")
    for bar, val in zip(bars, top_hc["Nb_Sales"]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                str(int(val)), va="center", fontsize=8)
    handles_hc = [mpatches.Patch(color=pal_hc[i], label=f"Cluster {i}") for i in range(hc_k)]
    ax.legend(handles=handles_hc, fontsize=8)
    ax.set_title(f"Top {top_n} produits — Hiérarchique")
    ax.set_xlabel("Nombre de ventes")
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.subheader("📋 Tableau produits — Hiérarchique")
    st.dataframe(
        df_hc[["Nom_produit","Avg_Price","Nb_Sales","Cluster_HC"]].sort_values("Nb_Sales", ascending=False).reset_index(drop=True).rename(columns={"Avg_Price":"Prix Moyen","Nb_Sales":"Nb Ventes","Cluster_HC":"Cluster"}),
        use_container_width=True, height=350
    )


# ══════════════════════════════════════════════════════════════
# TAB 3 — COMPARAISON
# ══════════════════════════════════════════════════════════════
with tab3:
    st.header("⚖️ Comparaison des performances — GMM vs Hiérarchique")
    st.markdown("---")

    # ── Tableau métriques ──
    st.subheader("📐 Tableau des métriques")
    scores_df = pd.DataFrame({
        "Métrique": [
            "Nombre de clusters",
            "Silhouette ↑  (max = meilleur)",
            "Davies-Bouldin ↓  (min = meilleur)",
            "Calinski-Harabasz ↑  (max = meilleur)",
        ],
        "GMM":           [gmm_k, round(gmm_sil,3), round(gmm_db,3), round(gmm_ch,1)],
        "Hiérarchique":  [hc_k,  round(hc_sil,3),  round(hc_db,3),  round(hc_ch,1)],
    })
    st.dataframe(scores_df.set_index("Métrique"), use_container_width=True)
    st.markdown("---")

    col_l, col_r = st.columns(2)

    # ── Silhouette ──
    with col_l:
        st.subheader("Silhouette Score")
        fig, ax = plt.subplots(figsize=(5, 4))
        vals = [gmm_sil, hc_sil]
        colors_bar = ["#7F77DD","#1D9E75"]
        bars = ax.bar(["GMM","Hiérarchique"], vals, color=colors_bar, edgecolor="white", width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", fontweight="bold")
        ax.set_ylim(0, 1); ax.set_title("Silhouette (↑ meilleur)")
        ax.spines[["top","right"]].set_visible(False); fig.tight_layout()
        st.pyplot(fig); plt.close()

    # ── Davies-Bouldin ──
    with col_r:
        st.subheader("Davies-Bouldin Score")
        fig, ax = plt.subplots(figsize=(5, 4))
        vals_db = [gmm_db, hc_db]
        bars = ax.bar(["GMM","Hiérarchique"], vals_db, color=["#EF9F27","#E75480"], edgecolor="white", width=0.5)
        for bar, v in zip(bars, vals_db):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", fontweight="bold")
        ax.set_title("Davies-Bouldin (↓ meilleur)")
        ax.spines[["top","right"]].set_visible(False); fig.tight_layout()
        st.pyplot(fig); plt.close()

    # ── Calinski ──
    st.subheader("Calinski-Harabasz Score")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    vals_ch = [gmm_ch, hc_ch]
    bars = ax.barh(["GMM","Hiérarchique"], vals_ch, color=["#7F77DD","#1D9E75"], edgecolor="white")
    for bar, v in zip(bars, vals_ch):
        ax.text(v + 1, bar.get_y() + bar.get_height()/2, f"{v:.1f}", va="center", fontweight="bold")
    ax.set_title("Calinski-Harabasz (↑ meilleur)"); ax.set_xlabel("Score")
    ax.spines[["top","right"]].set_visible(False); fig.tight_layout()
    st.pyplot(fig); plt.close()
    st.markdown("---")

    # ── PCA côte à côte ──
    st.subheader("🗺️ Visualisation PCA — Côte à côte")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#F7F7F5")

    for ax, (df_plot, col, k, pal, title, score) in zip(axes, [
        (df_gmm, "Cluster_GMM", gmm_k, get_palette(gmm_k), "GMM", gmm_sil),
        (df_hc,  "Cluster_HC",  hc_k,  get_palette(hc_k),  "Hiérarchique", hc_sil),
    ]):
        ax.set_facecolor("#F0F0ED")
        ax.grid(True, linestyle="--", linewidth=0.5, color="white")
        for c in range(k):
            grp = df_plot[df_plot[col] == c]
            ax.scatter(grp["PCA1"], grp["PCA2"], color=pal[c], label=f"C{c}",
                       s=40, alpha=0.8, edgecolors="white", lw=0.4)
        ax.set_xlabel(f"PC1 {var_ratio[0]*100:.1f}%")
        ax.set_ylabel(f"PC2 {var_ratio[1]*100:.1f}%")
        ax.set_title(f"{title} (K={k})  — Silhouette: {score:.3f}", fontweight="bold")
        ax.legend(fontsize=7)

    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Scatter original côte à côte ──
    st.subheader("📌 Espace Prix × Ventes — Côte à côte")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (df_plot, col, k, pal, title) in zip(axes, [
        (df_gmm, "Cluster_GMM", gmm_k, get_palette(gmm_k), "GMM"),
        (df_hc,  "Cluster_HC",  hc_k,  get_palette(hc_k),  "Hiérarchique"),
    ]):
        for c in range(k):
            grp = df_plot[df_plot[col] == c]
            ax.scatter(grp["Avg_Price"], grp["Nb_Sales"], color=pal[c], label=f"Cluster {c}",
                       s=50, alpha=0.8, edgecolors="white", lw=0.4)
        ax.set_xlabel("Prix moyen"); ax.set_ylabel("Nb Ventes")
        ax.set_title(title); ax.legend(fontsize=8)
        ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout(); st.pyplot(fig); plt.close()
    st.markdown("---")

    # ── Heatmaps côte à côte ──
    st.subheader("🌡️ Heatmaps RFM — Côte à côte")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (profile, cmap, title) in zip(axes, [
        (df_gmm.groupby("Cluster_GMM")[["Avg_Price","Nb_Sales"]].mean(), "YlOrBr", "GMM"),
        (df_hc.groupby("Cluster_HC")[["Avg_Price","Nb_Sales"]].mean(),   "YlGnBu", "Hiérarchique"),
    ]):
        p_norm = (profile - profile.min()) / (profile.max() - profile.min())
        sns.heatmap(p_norm, annot=profile.round(1), fmt=".1f", cmap=cmap,
                    linewidths=0.5, linecolor="white", ax=ax)
        ax.set_title(f"Profil {title}"); ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    plt.tight_layout(); st.pyplot(fig); plt.close()
    st.markdown("---")

    # ── Synthèse finale ──
    st.subheader("🏆 Synthèse")
    winner_sil = "GMM" if gmm_sil > hc_sil else "Hiérarchique"
    winner_db  = "GMM" if gmm_db  < hc_db  else "Hiérarchique"
    winner_ch  = "GMM" if gmm_ch  > hc_ch  else "Hiérarchique"

    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Meilleur Silhouette",        winner_sil)
    sc2.metric("Meilleur Davies-Bouldin",    winner_db)
    sc3.metric("Meilleur Calinski-Harabasz", winner_ch)

    gmm_wins = [winner_sil, winner_db, winner_ch].count("GMM")
    hc_wins  = 3 - gmm_wins

    if gmm_wins > hc_wins:
        st.success(f"✅ **GMM** remporte {gmm_wins}/3 métriques — meilleure segmentation globale.")
    elif hc_wins > gmm_wins:
        st.success(f"✅ **Hiérarchique** remporte {hc_wins}/3 métriques — meilleure segmentation globale.")
    else:
        st.info("🤝 Les deux modèles sont équivalents — le choix dépend du contexte métier.")

    st.info(f"""
**Rappel des paramètres**  
- **GMM** : K = {gmm_k} (sélection automatique via BIC)  
- **Hiérarchique** : K = {hc_k} (sélection automatique via Elbow) · Linkage affiché : `{hc_linkage_method}`  
- **Top N produits** affiché : {top_n}  ← ajustable dans la barre latérale
    """)