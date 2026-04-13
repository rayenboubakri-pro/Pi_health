"""
Détection de Produits Risqués - DW_PI
Interface Streamlit unifiée : LOF + Isolation Forest
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pyodbc
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest

# ─────────────────────────────────────────────
# CONFIG PAGE
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Produits Risqués – DW_PI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# STYLE CUSTOM
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2rem; font-weight: 800;
        background: linear-gradient(90deg, #1a73e8, #e8390a);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle { color: #666; font-size: 0.95rem; margin-bottom: 1.5rem; }
    .metric-card {
        background: #f7f9fc; border-radius: 12px; padding: 1rem 1.4rem;
        border-left: 5px solid; margin-bottom: 0.5rem;
    }
    .metric-card.lof  { border-color: #1a73e8; }
    .metric-card.if_  { border-color: #e8390a; }
    .metric-card.both { border-color: #9c27b0; }
    .badge-anomaly {
        background:#ffe0e0; color:#c0392b; padding:2px 8px;
        border-radius:8px; font-size:0.8rem; font-weight:600;
    }
    .badge-ok {
        background:#e0f7ea; color:#1b7a3e; padding:2px 8px;
        border-radius:8px; font-size:0.8rem; font-weight:600;
    }
    .section-header {
        font-size:1.1rem; font-weight:700; margin:1.2rem 0 0.4rem;
        border-bottom: 2px solid #eee; padding-bottom: 4px;
    }
    .code-block {
        background:#1e1e2e; color:#cdd6f4; border-radius:8px;
        padding:1rem; font-family:monospace; font-size:0.82rem;
        white-space:pre-wrap; overflow-x:auto;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONNEXION
# ─────────────────────────────────────────────
CONN_STR = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=RAYEN_BOUBAKRI,1433;"
    "DATABASE=DW_PI;"
    "UID=talend;"
    "PWD=talend;"
    "Encrypt=no;"
    "TrustServerCertificate=yes;"
)

@st.cache_data(show_spinner=False)
def charger_table(nom_table, nombre_lignes=None):
    """Charge les données d'une table SQL Server."""
    try:
        conn = pyodbc.connect(CONN_STR, timeout=30)
        query = (
            f"SELECT TOP {nombre_lignes} * FROM {nom_table}"
            if nombre_lignes
            else f"SELECT * FROM {nom_table}"
        )
        df = pd.read_sql(query, conn)
        conn.close()
        return df, None
    except Exception as e:
        return None, str(e)


def charger_donnees():
    """Charge Fact_Competitive + Produit_Concurrentiel."""
    df_fact, err1 = charger_table("Fact_Competitive")
    df_prod, err2 = charger_table("Produit_Concurrentiel")
    return df_fact, df_prod, err1 or err2


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Paramètres")
    st.markdown("---")

    contamination = st.slider(
        "Taux de contamination",
        min_value=0.01, max_value=0.30, value=0.10, step=0.01,
        help="Proportion estimée d'anomalies dans les données"
    )
    n_neighbors = st.slider(
        "LOF – n_neighbors", min_value=5, max_value=50, value=20, step=5,
        help="Nombre de voisins pour le Local Outlier Factor"
    )
    top_n = st.slider("Top N produits à afficher", 5, 20, 10)

    st.markdown("---")
    st.markdown("### 📋 Connexion")
    st.code(
        "SERVER : RAYEN_BOUBAKRI,1433\n"
        "DB     : DW_PI\n"
        "USER   : talend",
        language="text",
    )
    run_btn = st.button("🚀 Lancer l'analyse", use_container_width=True, type="primary")
    st.markdown("---")
    st.markdown("<small>DW_PI · Détection anomalies</small>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# EN-TÊTE
# ─────────────────────────────────────────────
st.markdown('<div class="main-title">🔬 Détection de Produits Risqués</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Analyse comparative : Local Outlier Factor (LOF) vs Isolation Forest (IF) · Source : DW_PI</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ONGLETS PRINCIPAUX
# ─────────────────────────────────────────────
tab_lof, tab_if, tab_compare, tab_code = st.tabs([
    "🔵 Local Outlier Factor",
    "🔴 Isolation Forest",
    "⚖️ Comparaison",
    "📄 Code source",
])

# ════════════════════════════════════════════
# CHARGEMENT DES DONNÉES (partagé)
# ════════════════════════════════════════════
if "df_result" not in st.session_state:
    st.session_state.df_result = None
    st.session_state.loaded = False
    st.session_state.error = None

if run_btn:
    with st.spinner("Connexion au DataWarehouse…"):
        df_fact, df_prod, err = charger_donnees()

    if err:
        st.session_state.error = err
        st.session_state.loaded = False
    else:
        # ── Features ──
        df_sup = df_fact.groupby("Produit_Concurrentiel_Id").agg(
            Avg_Price=("Prix", "mean"),
            Nb_Sales=("Prix", "count"),
        ).reset_index()
        df_sup = df_sup.merge(df_prod, left_on="Produit_Concurrentiel_Id", right_on="Id", how="left")

        features = df_sup[["Avg_Price", "Nb_Sales"]]
        scaler = StandardScaler()
        X = scaler.fit_transform(features)

        # ── LOF ──
        lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
        df_sup["Anomaly_LOF"] = lof.fit_predict(X)
        df_sup["Risk_Score_LOF"] = (df_sup["Anomaly_LOF"] == -1).astype(int)

        # ── Isolation Forest ──
        iso = IsolationForest(contamination=contamination, random_state=42)
        df_sup["Anomaly_IF"] = iso.fit_predict(X)
        df_sup["Risk_Score_IF"] = (df_sup["Anomaly_IF"] == -1).astype(int)

        # ── Accord ──
        df_sup["Both_Anomaly"] = (
            (df_sup["Anomaly_LOF"] == -1) & (df_sup["Anomaly_IF"] == -1)
        ).astype(int)

        st.session_state.df_result = df_sup
        st.session_state.loaded = True
        st.session_state.error = None
        st.session_state.contamination = contamination
        st.session_state.top_n = top_n

# ─────────────────────────────────────────────
# AFFICHAGE ERREUR
# ─────────────────────────────────────────────
if st.session_state.error:
    st.error(f"❌ Erreur de connexion : {st.session_state.error}")

# ════════════════════════════════════════════════
# TAB 1 – LOCAL OUTLIER FACTOR
# ════════════════════════════════════════════════
with tab_lof:
    if not st.session_state.loaded:
        st.info("👈 Configurez les paramètres et cliquez sur **Lancer l'analyse**.")
    else:
        df = st.session_state.df_result
        rate_lof = (df["Anomaly_LOF"] == -1).mean()
        top_lof = df.sort_values("Risk_Score_LOF", ascending=False).head(st.session_state.top_n)

        # Métriques
        c1, c2, c3 = st.columns(3)
        c1.metric("📦 Total produits", f"{len(df):,}")
        c2.metric("⚠️ Anomalies LOF", f"{int(df['Risk_Score_LOF'].sum()):,}", f"{rate_lof:.1%}")
        c3.metric("✅ Produits normaux", f"{int((df['Anomaly_LOF'] == 1).sum()):,}")

        st.markdown("---")

        col_chart, col_table = st.columns([3, 2])

        with col_chart:
            st.markdown('<div class="section-header">📊 Top produits risqués (LOF)</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(8, 5))
            colors = ["#1a73e8" if s == 1 else "#90bfff" for s in top_lof["Risk_Score_LOF"]]
            bars = ax.barh(top_lof["Nom_produit"], top_lof["Risk_Score_LOF"], color=colors)
            ax.set_xlabel("Risk Score (1 = anomalie)")
            ax.set_title(f"Top {st.session_state.top_n} Produits Risqués – LOF", fontweight="bold")
            ax.invert_yaxis()
            ax.set_xlim(0, 1.3)
            for bar in bars:
                w = bar.get_width()
                if w > 0:
                    ax.text(w + 0.02, bar.get_y() + bar.get_height()/2,
                            "ANOMALIE", va="center", fontsize=8, color="#c0392b", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        with col_table:
            st.markdown('<div class="section-header">📋 Tableau Top LOF</div>', unsafe_allow_html=True)
            display_lof = top_lof[["Nom_produit", "Avg_Price", "Nb_Sales", "Risk_Score_LOF"]].copy()
            display_lof["Avg_Price"] = display_lof["Avg_Price"].round(2)
            display_lof.columns = ["Produit", "Prix Moy.", "Nb Ventes", "Risque"]
            st.dataframe(
                display_lof.style.applymap(
                    lambda v: "background-color:#ffe0e0; color:#c0392b; font-weight:bold"
                    if v == 1 else "background-color:#e0f7ea; color:#1b7a3e",
                    subset=["Risque"],
                ),
                use_container_width=True, hide_index=True,
            )

        st.markdown("---")
        st.markdown('<div class="section-header">🗺️ Nuage de points – Espace des features (LOF)</div>', unsafe_allow_html=True)

        fig2, ax2 = plt.subplots(figsize=(10, 4))
        normal = df[df["Anomaly_LOF"] == 1]
        anomaly = df[df["Anomaly_LOF"] == -1]
        ax2.scatter(normal["Avg_Price"], normal["Nb_Sales"], c="#90bfff", alpha=0.5, label="Normal", s=30)
        ax2.scatter(anomaly["Avg_Price"], anomaly["Nb_Sales"], c="#1a73e8", edgecolors="#0d47a1",
                    alpha=0.9, label="Anomalie LOF", s=60, zorder=5)
        ax2.set_xlabel("Prix Moyen (DT)")
        ax2.set_ylabel("Nombre de Ventes")
        ax2.set_title("Distribution des produits – LOF", fontweight="bold")
        ax2.legend()
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

# ════════════════════════════════════════════════
# TAB 2 – ISOLATION FOREST
# ════════════════════════════════════════════════
with tab_if:
    if not st.session_state.loaded:
        st.info("👈 Configurez les paramètres et cliquez sur **Lancer l'analyse**.")
    else:
        df = st.session_state.df_result
        rate_if = (df["Anomaly_IF"] == -1).mean()
        top_if = df.sort_values("Risk_Score_IF", ascending=False).head(st.session_state.top_n)

        c1, c2, c3 = st.columns(3)
        c1.metric("📦 Total produits", f"{len(df):,}")
        c2.metric("⚠️ Anomalies IF", f"{int(df['Risk_Score_IF'].sum()):,}", f"{rate_if:.1%}")
        c3.metric("✅ Produits normaux", f"{int((df['Anomaly_IF'] == 1).sum()):,}")

        st.markdown("---")

        col_chart, col_table = st.columns([3, 2])

        with col_chart:
            st.markdown('<div class="section-header">📊 Top produits risqués (Isolation Forest)</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(8, 5))
            colors_if = ["#e8390a" if s == 1 else "#f7bdb4" for s in top_if["Risk_Score_IF"]]
            bars = ax.barh(top_if["Nom_produit"], top_if["Risk_Score_IF"], color=colors_if)
            ax.set_xlabel("Risk Score (1 = anomalie)")
            ax.set_title(f"Top {st.session_state.top_n} Produits Risqués – Isolation Forest", fontweight="bold")
            ax.invert_yaxis()
            ax.set_xlim(0, 1.3)
            for bar in bars:
                w = bar.get_width()
                if w > 0:
                    ax.text(w + 0.02, bar.get_y() + bar.get_height()/2,
                            "ANOMALIE", va="center", fontsize=8, color="#c0392b", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        with col_table:
            st.markdown('<div class="section-header">📋 Tableau Top IF</div>', unsafe_allow_html=True)
            display_if = top_if[["Nom_produit", "Avg_Price", "Nb_Sales", "Risk_Score_IF"]].copy()
            display_if["Avg_Price"] = display_if["Avg_Price"].round(2)
            display_if.columns = ["Produit", "Prix Moy.", "Nb Ventes", "Risque"]
            st.dataframe(
                display_if.style.applymap(
                    lambda v: "background-color:#ffe0e0; color:#c0392b; font-weight:bold"
                    if v == 1 else "background-color:#e0f7ea; color:#1b7a3e",
                    subset=["Risque"],
                ),
                use_container_width=True, hide_index=True,
            )

        st.markdown("---")
        st.markdown('<div class="section-header">🗺️ Nuage de points – Espace des features (IF)</div>', unsafe_allow_html=True)

        fig2, ax2 = plt.subplots(figsize=(10, 4))
        normal_if = df[df["Anomaly_IF"] == 1]
        anomaly_if = df[df["Anomaly_IF"] == -1]
        ax2.scatter(normal_if["Avg_Price"], normal_if["Nb_Sales"], c="#f7bdb4", alpha=0.5, label="Normal", s=30)
        ax2.scatter(anomaly_if["Avg_Price"], anomaly_if["Nb_Sales"], c="#e8390a", edgecolors="#8b1a00",
                    alpha=0.9, label="Anomalie IF", s=60, zorder=5)
        ax2.set_xlabel("Prix Moyen (DT)")
        ax2.set_ylabel("Nombre de Ventes")
        ax2.set_title("Distribution des produits – Isolation Forest", fontweight="bold")
        ax2.legend()
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

# ════════════════════════════════════════════════
# TAB 3 – COMPARAISON
# ════════════════════════════════════════════════
with tab_compare:
    if not st.session_state.loaded:
        st.info("👈 Configurez les paramètres et cliquez sur **Lancer l'analyse**.")
    else:
        df = st.session_state.df_result

        n_lof  = int(df["Risk_Score_LOF"].sum())
        n_if   = int(df["Risk_Score_IF"].sum())
        n_both = int(df["Both_Anomaly"].sum())
        n_only_lof = n_lof - n_both
        n_only_if  = n_if  - n_both
        total  = len(df)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🔵 Anomalies LOF", n_lof, f"{n_lof/total:.1%}")
        c2.metric("🔴 Anomalies IF",  n_if,  f"{n_if/total:.1%}")
        c3.metric("🟣 Accord (les deux)", n_both, f"{n_both/total:.1%}")
        c4.metric("📦 Total produits", total)

        st.markdown("---")

        col1, col2 = st.columns(2)

        # Diagramme de Venn simplifié (barres)
        with col1:
            st.markdown('<div class="section-header">📊 Répartition des détections</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(6, 4))
            categories = ["LOF seul", "IF seul", "Les deux\n(accord)"]
            values = [n_only_lof, n_only_if, n_both]
            colors_v = ["#1a73e8", "#e8390a", "#9c27b0"]
            bars = ax.bar(categories, values, color=colors_v, edgecolor="white", linewidth=1.5)
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                        str(val), ha="center", fontweight="bold")
            ax.set_ylabel("Nombre de produits")
            ax.set_title("Comparaison des détections d'anomalies", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # Scatter couleur selon accord
        with col2:
            st.markdown('<div class="section-header">🗺️ Carte des anomalies (accord visuel)</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(6, 4))

            def cat_color(row):
                if row["Both_Anomaly"] == 1:
                    return "#9c27b0"
                elif row["Anomaly_LOF"] == -1:
                    return "#1a73e8"
                elif row["Anomaly_IF"] == -1:
                    return "#e8390a"
                return "#ccc"

            df["_color"] = df.apply(cat_color, axis=1)
            for color, label in [("#ccc","Normal"), ("#1a73e8","LOF seul"), ("#e8390a","IF seul"), ("#9c27b0","Accord")]:
                mask = df["_color"] == color
                ax.scatter(df.loc[mask,"Avg_Price"], df.loc[mask,"Nb_Sales"],
                           c=color, label=label, alpha=0.7, s=25,
                           edgecolors="none" if color == "#ccc" else "white", linewidths=0.4)
            ax.set_xlabel("Prix Moyen (DT)")
            ax.set_ylabel("Nombre de Ventes")
            ax.set_title("LOF vs IF – Vue unifiée", fontweight="bold")
            ax.legend(fontsize=8)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        st.markdown("---")
        st.markdown('<div class="section-header">🟣 Produits détectés par LES DEUX modèles (accord)</div>', unsafe_allow_html=True)

        df_both = df[df["Both_Anomaly"] == 1][["Nom_produit","Avg_Price","Nb_Sales","Risk_Score_LOF","Risk_Score_IF"]].copy()
        df_both["Avg_Price"] = df_both["Avg_Price"].round(2)
        df_both.columns = ["Produit","Prix Moy.","Nb Ventes","Risque LOF","Risque IF"]
        st.dataframe(df_both, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown('<div class="section-header">💾 Export des résultats</div>', unsafe_allow_html=True)

        col_dl1, col_dl2, col_dl3 = st.columns(3)
        export_lof = df[df["Anomaly_LOF"] == -1][["Nom_produit","Avg_Price","Nb_Sales","Risk_Score_LOF"]]
        export_if  = df[df["Anomaly_IF"]  == -1][["Nom_produit","Avg_Price","Nb_Sales","Risk_Score_IF"]]
        export_all = df[["Nom_produit","Avg_Price","Nb_Sales","Risk_Score_LOF","Risk_Score_IF","Both_Anomaly"]]

        col_dl1.download_button("⬇️ Export LOF (.csv)", export_lof.to_csv(index=False),
                                file_name="anomalies_LOF.csv", mime="text/csv", use_container_width=True)
        col_dl2.download_button("⬇️ Export IF (.csv)", export_if.to_csv(index=False),
                                file_name="anomalies_IF.csv", mime="text/csv", use_container_width=True)
        col_dl3.download_button("⬇️ Export complet (.csv)", export_all.to_csv(index=False),
                                file_name="anomalies_complet.csv", mime="text/csv", use_container_width=True)

# ════════════════════════════════════════════════
# TAB 4 – CODE SOURCE
# ════════════════════════════════════════════════
with tab_code:
    st.markdown("### 📓 Code source des notebooks")

    lof_code = '''# =============================================================
# LOCAL OUTLIER FACTOR - PRODUITS RISQUÉS  (if.ipynb)
# =============================================================

import pyodbc, pandas as pd, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor

# 1. CONNEXION
conn = pyodbc.connect(
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=RAYEN_BOUBAKRI,1433;"
    "DATABASE=DW_PI;"
    "UID=talend; PWD=talend; Encrypt=no; TrustServerCertificate=yes;"
)

df      = pd.read_sql("SELECT Prix, Date_Id, Produit_Concurrentiel_Id FROM Fact_Competitive", conn)
df_prod = pd.read_sql("SELECT Id, Nom_produit FROM Produit_Concurrentiel", conn)
conn.close()

# 2. FEATURES
df_sup = df.groupby("Produit_Concurrentiel_Id").agg({"Prix": ["mean","count"]})
df_sup.columns = ["Avg_Price","Nb_Sales"]
df_sup = df_sup.reset_index().merge(df_prod, left_on="Produit_Concurrentiel_Id", right_on="Id")

# 3. MODEL LOF
X = StandardScaler().fit_transform(df_sup[["Avg_Price","Nb_Sales"]])
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.1)
df_sup["Anomaly_LOF"]   = lof.fit_predict(X)
df_sup["Risk_Score_LOF"] = (df_sup["Anomaly_LOF"] == -1).astype(int)

# 4. TOP 10 RISQUES
top10 = df_sup.sort_values("Risk_Score_LOF", ascending=False).head(10)
print(top10[["Nom_produit","Avg_Price","Nb_Sales","Risk_Score_LOF"]])

# 5. VISUALISATION
plt.figure(figsize=(10,5))
plt.barh(top10["Nom_produit"], top10["Risk_Score_LOF"], color="blue")
plt.title("Top 10 Produits Risqués – LOF")
plt.gca().invert_yaxis(); plt.show()

# Score final
lof_rate = (df_sup["Anomaly_LOF"] == -1).mean()
print(f"Taux anomalies LOF : {lof_rate:.3f}")   # → 0.100

# 6. EXPORT
df_sup.to_excel("produits_risque_LOF.xlsx", index=False)'''

    if_code = '''# =============================================================
# ISOLATION FOREST - PRODUITS RISQUÉS  (lof.ipynb)
# =============================================================

import pyodbc, pandas as pd, matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# 1. CONNEXION (identique LOF)
conn = pyodbc.connect(...)
df      = pd.read_sql("SELECT Prix, Date_Id, Produit_Concurrentiel_Id FROM Fact_Competitive", conn)
df_prod = pd.read_sql("SELECT Id, Nom_produit FROM Produit_Concurrentiel", conn)
conn.close()

# 2. FEATURES (identique)
df_sup = df.groupby("Produit_Concurrentiel_Id").agg({"Prix":["mean","count"]})
df_sup.columns = ["Avg_Price","Nb_Sales"]
df_sup = df_sup.reset_index().merge(df_prod, left_on="Produit_Concurrentiel_Id", right_on="Id")

# 3. MODEL ISOLATION FOREST
X = StandardScaler().fit_transform(df_sup[["Avg_Price","Nb_Sales"]])
iso = IsolationForest(contamination=0.1, random_state=42)
df_sup["Anomaly_IF"]   = iso.fit_predict(X)
df_sup["Risk_Score_IF"] = (df_sup["Anomaly_IF"] == -1).astype(int)

# 4. TOP 10 RISQUES
top10 = df_sup.sort_values("Risk_Score_IF", ascending=False).head(10)
print(top10[["Nom_produit","Avg_Price","Nb_Sales","Risk_Score_IF"]])

# 5. VISUALISATION
plt.figure(figsize=(10,5))
plt.barh(top10["Nom_produit"], top10["Risk_Score_IF"], color="red")
plt.title("Top 10 Produits Risqués – Isolation Forest")
plt.gca().invert_yaxis(); plt.show()

# Score final
if_rate = (df_sup["Anomaly_IF"] == -1).mean()
print(f"Taux anomalies IF : {if_rate:.3f}")   # → 0.100

# 6. EXPORT
df_sup.to_excel("produits_risque_IF.xlsx", index=False)'''

    st.markdown("#### 🔵 if.ipynb — Local Outlier Factor")
    st.code(lof_code, language="python")

    st.markdown("#### 🔴 lof.ipynb — Isolation Forest")
    st.code(if_code, language="python")

    st.markdown("---")
    st.markdown("#### 📤 Résultats des notebooks (sorties originales)")

    r1, r2 = st.columns(2)
    with r1:
        st.markdown("**🔵 Taux LOF**")
        st.success("Taux anomalies LOF : **0.100** (10%)")
        st.markdown("**Top 10 LOF (extrait)**")
        st.code("""AKTIV URICALM 30 GELULES         | 40.65 | 97  | 1
BIO ORIENT Huile d'amande 10ML   | 40.42 | 62  | 1
DUCRAY DEXYANE BAUME EMOLLIENT   | 38.34 | 94  | 1
CeraVe Gel Moussant 236ML        | 42.63 | 104 | 1
LIERAC HOMME BAUME APRES RASAGE  | 38.47 | 104 | 1""", language="text")

    with r2:
        st.markdown("**🔴 Taux IF**")
        st.success("Taux anomalies IF : **0.100** (10%)")
        st.markdown("**Top 10 IF (extrait)**")
        st.code("""AKTIV URICALM 30 GELULES         | 40.65 | 97  | 1
ALMAFLORE HE Lavande Fine 10ML   | 44.18 | 101 | 1
CeraVe Gel Moussant 236ML        | 42.63 | 104 | 1
BIOGATRANA BERBERINE 97% 30 GEL  | 37.55 | 77  | 1
LIERAC HOMME BAUME APRES RASAGE  | 38.47 | 104 | 1""", language="text")