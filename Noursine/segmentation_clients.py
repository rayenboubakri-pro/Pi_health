# =============================================================
# STREAMLIT APP — RFM Clustering : K-Means vs DBSCAN
# =============================================================
import streamlit as st
import pyodbc
import pandas as pd
import numpy as np
from datetime import datetime

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="RFM Clustering — K-Means vs DBSCAN",
    page_icon="🔍",
    layout="wide",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .stTabs [data-baseweb="tab"] { font-size: 16px; font-weight: 600; }
    .metric-card {
        background: #f0f4ff;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 8px;
        border-left: 4px solid #4a6fa5;
    }
    .score-good  { color: #1a8a4a; font-weight: bold; }
    .score-warn  { color: #d97706; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

st.title("🔍 Segmentation Clients RFM — K-Means vs DBSCAN")
st.markdown("---")

# ─────────────────────────────────────────────
# SQL CONNECTION
# ─────────────────────────────────────────────
class SQLServerConnection:
    def __init__(self):
        self.server = "RAYEN_BOUBAKRI"
        self.port = 1433
        self.database = "DW_PI"
        self.username = "talend"
        self.password = "talend"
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
# LOAD + RFM
# ─────────────────────────────────────────────
@st.cache_data(show_spinner="Chargement des données SQL Server…")
def load_data():
    df_clients = db.execute_query("SELECT Id, Name, CompanyTypeName FROM DimClients")
    df_trans   = db.execute_query("SELECT fk_clients, FinalPrice, fk_date FROM Fact_Vente")
    return df_clients, df_trans


@st.cache_data(show_spinner="Calcul RFM…")
def build_rfm(_df_trans):
    def decode_date(d):
        d = str(int(d))
        return datetime(int(d[0:4]), int(d[4:6]), min(int(d[6:8]), 28))

    df = _df_trans.copy()
    df["date_parsed"] = df["fk_date"].apply(decode_date)
    ref = datetime.today()

    rfm = df.groupby("fk_clients").agg(
        Recency   =("date_parsed", lambda x: (ref - x.max()).days),
        Frequency =("fk_clients", "count"),
        Monetary  =("FinalPrice", "sum"),
    ).reset_index().rename(columns={"fk_clients": "client_id"})

    features = rfm[["Recency", "Frequency", "Monetary"]].copy()
    features["Frequency"] = np.log1p(features["Frequency"])
    features["Monetary"]  = np.log1p(features["Monetary"])

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    return rfm, features_scaled, scaler


# ─────────────────────────────────────────────
# KMEANS
# ─────────────────────────────────────────────
@st.cache_data(show_spinner="Entraînement K-Means…")
def run_kmeans(_features_scaled, _scaler):
    inertias = []
    K_range = range(2, 10)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(_features_scaled)
        inertias.append(km.inertia_)

    diffs  = np.diff(inertias)
    diffs2 = np.diff(diffs)
    best_k = list(K_range)[np.argmax(diffs2) + 1]

    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(_features_scaled)

    sil = silhouette_score(_features_scaled, labels)
    db_ = davies_bouldin_score(_features_scaled, labels)
    ch  = calinski_harabasz_score(_features_scaled, labels)

    centroids = _scaler.inverse_transform(kmeans.cluster_centers_)
    df_clusters = pd.DataFrame({
        "cluster"  : list(range(best_k)),
        "Recency"  : [c[0] for c in centroids],
        "Frequency": [np.expm1(c[1]) for c in centroids],
        "Monetary" : [np.expm1(c[2]) for c in centroids],
    })
    df_clusters["score"] = (df_clusters["Frequency"] + df_clusters["Monetary"] - df_clusters["Recency"])
    df_clusters = df_clusters.sort_values("score", ascending=False).reset_index(drop=True)

    all_labels = ["Meilleur client","Client fidèle","Client potentiel","Client à risque",
                  "Client inactif","Nouveau client","Client occasionnel","Client perdu"]
    seg_labels = all_labels[:best_k]
    cluster_to_label = {row.cluster: seg_labels[i] for i, row in df_clusters.iterrows()}

    return labels, cluster_to_label, best_k, inertias, list(K_range), sil, db_, ch


# ─────────────────────────────────────────────
# DBSCAN
# ─────────────────────────────────────────────
@st.cache_data(show_spinner="Entraînement DBSCAN…")
def run_dbscan(_features_scaled, eps_value=0.8, min_samples=5):
    dbscan = DBSCAN(eps=eps_value, min_samples=min_samples)
    labels = dbscan.fit_predict(_features_scaled)

    mask = labels != -1
    n_clusters = len(set(labels[mask]))

    if n_clusters > 1:
        sil = silhouette_score(_features_scaled[mask], labels[mask])
        db_ = davies_bouldin_score(_features_scaled[mask], labels[mask])
        ch  = calinski_harabasz_score(_features_scaled[mask], labels[mask])
    else:
        sil = db_ = ch = float("nan")

    # K-Distance for eps hint
    neigh = NearestNeighbors(n_neighbors=5)
    neigh.fit(_features_scaled)
    distances, _ = neigh.kneighbors(_features_scaled)
    kdist = np.sort(distances[:, 4])

    return labels, sil, db_, ch, kdist


# ─────────────────────────────────────────────
# PCA
# ─────────────────────────────────────────────
@st.cache_data
def compute_pca(_features_scaled):
    pca = PCA(n_components=2)
    X = pca.fit_transform(_features_scaled)
    return X, pca.explained_variance_ratio_


# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
with st.spinner("Connexion à SQL Server…"):
    df_clients, df_trans = load_data()

if df_trans.empty:
    st.error("❌ Impossible de charger les données. Vérifiez la connexion SQL Server.")
    st.stop()

rfm, features_scaled, scaler = build_rfm(df_trans)

# ─────────────────────────────────────────────
# SIDEBAR PARAMS
# ─────────────────────────────────────────────
st.sidebar.title("⚙️ Paramètres")
st.sidebar.markdown("### DBSCAN")
eps_val      = st.sidebar.slider("eps",         0.1, 3.0, 0.8, 0.05)
min_samp_val = st.sidebar.slider("min_samples", 2,   20,  5)

# Run models
km_labels, cluster_to_label, best_k, inertias, K_range, km_sil, km_db, km_ch = run_kmeans(features_scaled, scaler)
db_labels, db_sil, db_db, db_ch, kdist = run_dbscan(features_scaled, eps_val, min_samp_val)

rfm["Cluster_KMeans"] = km_labels
rfm["Segment_KMeans"] = rfm["Cluster_KMeans"].map(cluster_to_label)
rfm["Cluster_DBSCAN"] = db_labels

X_pca, var_ratio = compute_pca(features_scaled)
rfm["PCA1"] = X_pca[:, 0]
rfm["PCA2"] = X_pca[:, 1]

result_km = df_clients.merge(
    rfm[["client_id","Recency","Frequency","Monetary","Segment_KMeans"]],
    left_on="Id", right_on="client_id", how="left"
)
result_km["Segment_KMeans"] = result_km["Segment_KMeans"].fillna("Aucune transaction")

result_db = df_clients.merge(
    rfm[["client_id","Cluster_DBSCAN"]],
    left_on="Id", right_on="client_id", how="left"
)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 K-Means", "🔵 DBSCAN", "⚖️ Comparaison"])


# ══════════════════════════════════════════════
# TAB 1 — K-MEANS
# ══════════════════════════════════════════════
with tab1:
    st.header(f"📊 Segmentation K-Means  (K = {best_k})")

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clusters", best_k)
    c2.metric("Silhouette ↑",       f"{km_sil:.3f}")
    c3.metric("Davies-Bouldin ↓",   f"{km_db:.3f}")
    c4.metric("Calinski-Harabasz ↑", f"{km_ch:.1f}")
    st.markdown("---")

    col_l, col_r = st.columns(2)

    # ── Elbow ──
    with col_l:
        st.subheader("Méthode du coude (Elbow)")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(K_range, inertias, marker="o", color="#4a6fa5", linewidth=2)
        ax.axvline(best_k, color="red", linestyle="--", label=f"Best K = {best_k}")
        ax.set_xlabel("Nombre de clusters"); ax.set_ylabel("Inertie")
        ax.set_title("Elbow — Inertie vs K"); ax.legend()
        fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── Distribution ──
    with col_r:
        st.subheader("Distribution des segments")
        counts = rfm["Segment_KMeans"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        counts.plot(kind="bar", ax=ax, color="#4a6fa5", edgecolor="white")
        ax.set_title("Clients par segment"); ax.set_xlabel(""); ax.set_ylabel("Nombre")
        plt.xticks(rotation=35, ha="right"); fig.tight_layout()
        st.pyplot(fig); plt.close()

    col_l2, col_r2 = st.columns(2)

    # ── PCA ──
    with col_l2:
        st.subheader("Projection PCA 2D")
        palette_km = ["#1D9E75","#378ADD","#EF9F27","#E75480","#9B59B6","#E74C3C","#F39C12","#2ECC71"]
        segs = rfm["Segment_KMeans"].unique()
        pal  = {s: palette_km[i % len(palette_km)] for i, s in enumerate(segs)}

        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_facecolor("#F7F7F5"); ax.set_facecolor("#F0F0ED")
        ax.grid(True, linestyle="--", linewidth=0.5, color="white")
        for seg in segs:
            grp = rfm[rfm["Segment_KMeans"] == seg]
            ax.scatter(grp["PCA1"], grp["PCA2"], c=pal[seg], label=seg, s=60, alpha=0.8, edgecolors="white", lw=0.5)
            cx, cy = grp["PCA1"].mean(), grp["PCA2"].mean()
            ax.scatter(cx, cy, c=pal[seg], s=250, marker="*", edgecolors="white", lw=1, zorder=6)
            std_x, std_y = grp["PCA1"].std(), grp["PCA2"].std()
            ax.add_patch(Ellipse(xy=(cx,cy), width=std_x*4, height=std_y*4,
                                 edgecolor=pal[seg], fc=pal[seg], alpha=0.08, lw=1.5, linestyle="--"))
        ax.set_xlabel(f"PC1 — {var_ratio[0]*100:.1f}%"); ax.set_ylabel(f"PC2 — {var_ratio[1]*100:.1f}%")
        ax.set_title("Clusters K-Means (PCA)")
        ax.legend(fontsize=7, loc="best"); fig.tight_layout()
        st.pyplot(fig); plt.close()

    # ── Heatmap ──
    with col_r2:
        st.subheader("Heatmap RFM par segment")
        profile_km = rfm.groupby("Segment_KMeans")[["Recency","Frequency","Monetary"]].mean()
        profile_km_norm = (profile_km - profile_km.min()) / (profile_km.max() - profile_km.min())
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(profile_km_norm, annot=profile_km.round(1), fmt=".1f",
                    cmap="RdYlGn", linewidths=0.5, linecolor="white", ax=ax)
        ax.set_title("Profil RFM — K-Means"); ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── RFM Bar ──
    st.subheader("Profil moyen RFM par segment")
    fig, ax = plt.subplots(figsize=(10, 4))
    profile_km.plot(kind="bar", ax=ax, colormap="viridis", edgecolor="white")
    ax.set_title("Moyenne Recency / Frequency / Monetary"); plt.xticks(rotation=35, ha="right")
    fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── Table clients ──
    st.subheader("📋 Clients avec segments K-Means")
    df_show = result_km[result_km["Segment_KMeans"] != "Aucune transaction"][["Id","Name","CompanyTypeName","Recency","Frequency","Monetary","Segment_KMeans"]].copy()
    df_show[["Recency","Frequency","Monetary"]] = df_show[["Recency","Frequency","Monetary"]].round(2)
    st.dataframe(df_show, use_container_width=True, height=350)


# ══════════════════════════════════════════════
# TAB 2 — DBSCAN
# ══════════════════════════════════════════════
with tab2:
    n_clusters_db = len(set(db_labels[db_labels != -1]))
    n_outliers    = int((db_labels == -1).sum())

    st.header(f"🔵 Segmentation DBSCAN  ({n_clusters_db} clusters, {n_outliers} outliers)")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Clusters",            n_clusters_db)
    c2.metric("Outliers (-1)",        n_outliers)
    c3.metric("Silhouette ↑",        f"{db_sil:.3f}" if not np.isnan(db_sil) else "N/A")
    c4.metric("Davies-Bouldin ↓",    f"{db_db:.3f}"  if not np.isnan(db_db)  else "N/A")
    c5.metric("Calinski-Harabasz ↑", f"{db_ch:.1f}"  if not np.isnan(db_ch)  else "N/A")
    st.markdown("---")

    col_l, col_r = st.columns(2)

    # ── K-Distance ──
    with col_l:
        st.subheader("K-Distance Graph (choix eps)")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(kdist, color="#4a6fa5", linewidth=1.5)
        ax.axhline(eps_val, color="red", linestyle="--", label=f"eps = {eps_val}")
        ax.set_xlabel("Points triés"); ax.set_ylabel("Distance au 5e voisin")
        ax.set_title("K-Distance Graph"); ax.legend(); fig.tight_layout()
        st.pyplot(fig); plt.close()

    # ── Distribution ──
    with col_r:
        st.subheader("Distribution des clusters DBSCAN")
        counts_db = pd.Series(db_labels).value_counts().sort_index()
        colors_db = ["red" if c == -1 else "#4a6fa5" for c in counts_db.index]
        fig, ax = plt.subplots(figsize=(6, 4))
        counts_db.plot(kind="bar", ax=ax, color=colors_db, edgecolor="white")
        ax.set_title("Clients par cluster DBSCAN"); ax.set_xlabel("Cluster (-1 = Outliers)")
        ax.set_ylabel("Nombre"); plt.xticks(rotation=0); fig.tight_layout()
        st.pyplot(fig); plt.close()

    col_l2, col_r2 = st.columns(2)

    # ── PCA DBSCAN ──
    with col_l2:
        st.subheader("Projection PCA 2D — DBSCAN")
        clusters_db = sorted(set(db_labels))
        palette_db  = plt.cm.tab10.colors

        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_facecolor("#F7F7F5"); ax.set_facecolor("#F0F0ED")
        ax.grid(True, linestyle="--", linewidth=0.5, color="white")
        for i, c in enumerate(clusters_db):
            grp = rfm[rfm["Cluster_DBSCAN"] == c]
            if c == -1:
                ax.scatter(grp["PCA1"], grp["PCA2"], c="red", marker="x", s=60, label="Outliers", zorder=4)
            else:
                ax.scatter(grp["PCA1"], grp["PCA2"], c=[palette_db[i % 10]], s=60,
                           alpha=0.8, edgecolors="white", lw=0.5, label=f"Cluster {c}", zorder=3)
        ax.set_xlabel(f"PC1 — {var_ratio[0]*100:.1f}%"); ax.set_ylabel(f"PC2 — {var_ratio[1]*100:.1f}%")
        ax.set_title("Clusters DBSCAN (PCA)"); ax.legend(fontsize=7); fig.tight_layout()
        st.pyplot(fig); plt.close()

    # ── Heatmap DBSCAN ──
    with col_r2:
        st.subheader("Heatmap RFM — DBSCAN")
        profile_db = rfm[rfm["Cluster_DBSCAN"] != -1].groupby("Cluster_DBSCAN")[["Recency","Frequency","Monetary"]].mean()
        if not profile_db.empty:
            profile_db_norm = (profile_db - profile_db.min()) / (profile_db.max() - profile_db.min())
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.heatmap(profile_db_norm, annot=profile_db.round(1), fmt=".1f",
                        cmap="RdYlGn", linewidths=0.5, linecolor="white", ax=ax)
            ax.set_title("Profil RFM — DBSCAN"); fig.tight_layout()
            st.pyplot(fig); plt.close()
        else:
            st.info("Pas assez de clusters valides pour la heatmap.")

    # ── Profil bar ──
    st.subheader("Profil moyen RFM par cluster DBSCAN")
    if not profile_db.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        profile_db.plot(kind="bar", ax=ax, colormap="viridis", edgecolor="white")
        ax.set_title("Moyenne R/F/M par cluster DBSCAN"); plt.xticks(rotation=0)
        fig.tight_layout(); st.pyplot(fig); plt.close()

    # ── Table clients DBSCAN ──
    st.subheader("📋 Clients avec clusters DBSCAN")
    df_db_show = result_db.dropna(subset=["Cluster_DBSCAN"]).copy()
    df_db_show["Cluster_DBSCAN"] = df_db_show["Cluster_DBSCAN"].astype(int)
    df_db_show["Statut"] = df_db_show["Cluster_DBSCAN"].apply(lambda x: "⚠️ Outlier" if x == -1 else f"Cluster {x}")
    st.dataframe(df_db_show[["Id","Name","CompanyTypeName","Cluster_DBSCAN","Statut"]], use_container_width=True, height=350)


# ══════════════════════════════════════════════
# TAB 3 — COMPARAISON
# ══════════════════════════════════════════════
with tab3:
    st.header("⚖️ Comparaison des performances — K-Means vs DBSCAN")
    st.markdown("---")

    # ── Scores table ──
    scores_df = pd.DataFrame({
        "Métrique": ["Silhouette ↑ (max = meilleur)", "Davies-Bouldin ↓ (min = meilleur)", "Calinski-Harabasz ↑ (max = meilleur)"],
        "K-Means":  [round(km_sil, 3), round(km_db, 3), round(km_ch, 1)],
        "DBSCAN":   [
            round(db_sil, 3) if not np.isnan(db_sil) else "N/A",
            round(db_db, 3)  if not np.isnan(db_db)  else "N/A",
            round(db_ch, 1)  if not np.isnan(db_ch)  else "N/A",
        ],
    })

    st.subheader("📐 Tableau des métriques")
    st.dataframe(scores_df.set_index("Métrique"), use_container_width=True)

    # ── Radar/Bar comparison ──
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Silhouette Score")
        fig, ax = plt.subplots(figsize=(5, 4))
        vals = [km_sil, db_sil if not np.isnan(db_sil) else 0]
        bars = ax.bar(["K-Means", "DBSCAN"], vals, color=["#4a6fa5","#1D9E75"], edgecolor="white", width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, f"{v:.3f}",
                    ha="center", fontweight="bold")
        ax.set_ylim(0, 1); ax.set_title("Silhouette (↑ meilleur)"); ax.set_ylabel("Score")
        ax.spines[["top","right"]].set_visible(False); fig.tight_layout()
        st.pyplot(fig); plt.close()

    with col_r:
        st.subheader("Davies-Bouldin Score")
        fig, ax = plt.subplots(figsize=(5, 4))
        vals_db = [km_db, db_db if not np.isnan(db_db) else 0]
        bars = ax.bar(["K-Means","DBSCAN"], vals_db, color=["#EF9F27","#E75480"], edgecolor="white", width=0.5)
        for bar, v in zip(bars, vals_db):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, f"{v:.3f}",
                    ha="center", fontweight="bold")
        ax.set_title("Davies-Bouldin (↓ meilleur)"); ax.set_ylabel("Score")
        ax.spines[["top","right"]].set_visible(False); fig.tight_layout()
        st.pyplot(fig); plt.close()

    # ── Calinski ──
    st.subheader("Calinski-Harabasz Score")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    vals_ch = [km_ch, db_ch if not np.isnan(db_ch) else 0]
    bars = ax.barh(["K-Means","DBSCAN"], vals_ch, color=["#4a6fa5","#1D9E75"], edgecolor="white")
    for bar, v in zip(bars, vals_ch):
        ax.text(v + 1, bar.get_y() + bar.get_height()/2, f"{v:.1f}", va="center", fontweight="bold")
    ax.set_title("Calinski-Harabasz (↑ meilleur)"); ax.set_xlabel("Score")
    ax.spines[["top","right"]].set_visible(False); fig.tight_layout()
    st.pyplot(fig); plt.close()

    st.markdown("---")

    # ── Side-by-side PCA ──
    st.subheader("🗺️ Visualisation PCA — Côte à côte")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#F7F7F5")

    # KMeans PCA
    ax = axes[0]
    ax.set_facecolor("#F0F0ED"); ax.grid(True, linestyle="--", linewidth=0.5, color="white")
    segs = rfm["Segment_KMeans"].unique()
    pal  = {s: palette_km[i % len(palette_km)] for i, s in enumerate(segs)}
    for seg in segs:
        grp = rfm[rfm["Segment_KMeans"] == seg]
        ax.scatter(grp["PCA1"], grp["PCA2"], c=pal[seg], label=seg, s=40, alpha=0.8, edgecolors="white", lw=0.4)
    ax.set_title(f"K-Means (K={best_k})  — Silhouette: {km_sil:.3f}", fontweight="bold")
    ax.set_xlabel(f"PC1 {var_ratio[0]*100:.1f}%"); ax.set_ylabel(f"PC2 {var_ratio[1]*100:.1f}%")
    ax.legend(fontsize=7)

    # DBSCAN PCA
    ax = axes[1]
    ax.set_facecolor("#F0F0ED"); ax.grid(True, linestyle="--", linewidth=0.5, color="white")
    for i, c in enumerate(sorted(set(db_labels))):
        grp = rfm[rfm["Cluster_DBSCAN"] == c]
        if c == -1:
            ax.scatter(grp["PCA1"], grp["PCA2"], c="red", marker="x", s=40, label="Outliers", zorder=4)
        else:
            ax.scatter(grp["PCA1"], grp["PCA2"], c=[palette_db[i % 10]], s=40,
                       alpha=0.8, edgecolors="white", lw=0.4, label=f"C{c}", zorder=3)
    ax.set_title(f"DBSCAN (eps={eps_val})  — Silhouette: {db_sil:.3f}" if not np.isnan(db_sil) else f"DBSCAN (eps={eps_val})", fontweight="bold")
    ax.set_xlabel(f"PC1 {var_ratio[0]*100:.1f}%"); ax.set_ylabel(f"PC2 {var_ratio[1]*100:.1f}%")
    ax.legend(fontsize=7)

    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Synthèse ──
    st.markdown("---")
    st.subheader("🏆 Synthèse")

    winner_sil = "K-Means" if km_sil > (db_sil if not np.isnan(db_sil) else -1) else "DBSCAN"
    winner_db  = "K-Means" if km_db  < (db_db  if not np.isnan(db_db)  else 9999) else "DBSCAN"
    winner_ch  = "K-Means" if km_ch  > (db_ch  if not np.isnan(db_ch)  else -1)   else "DBSCAN"

    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Meilleur Silhouette",        winner_sil)
    sc2.metric("Meilleur Davies-Bouldin",    winner_db)
    sc3.metric("Meilleur Calinski-Harabasz", winner_ch)

    km_wins = [winner_sil, winner_db, winner_ch].count("K-Means")
    db_wins = 3 - km_wins

    if km_wins > db_wins:
        st.success(f"✅ **K-Means** remporte {km_wins}/3 métriques — meilleure segmentation globale pour ces données.")
    elif db_wins > km_wins:
        st.success(f"✅ **DBSCAN** remporte {db_wins}/3 métriques — meilleure segmentation globale pour ces données.")
    else:
        st.info("🤝 Les deux modèles sont équivalents sur les métriques — le choix dépend du contexte métier.")

    st.info(f"""
**Rappel des paramètres utilisés**  
- **K-Means** : K = {best_k} (détection automatique via Elbow)  
- **DBSCAN**  : eps = {eps_val}, min_samples = {min_samp_val} ← ajustables dans la barre latérale
    """)