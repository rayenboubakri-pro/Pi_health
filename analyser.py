# professional_analytics_dashboard_v2.py
# Chatbot Pro avec requêtes SQL dynamiques - Analyse Multi-Domaine

import streamlit as st
import pandas as pd
import pyodbc
import requests
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from datetime import datetime
import warnings
import hashlib
import json
import re
warnings.filterwarnings('ignore')

# Configuration de la page
st.set_page_config(
    page_title="Professional Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configuration Ollama
OLLAMA_URL = "http://localhost:11434"
MODEL_NAME = "gemma3:1b"

# ─────────────────────────────────────────────
# CONNEXION BASE DE DONNÉES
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
# SCHÉMA DE LA BASE — fourni au chatbot
# ─────────────────────────────────────────────
DB_SCHEMA = """
Tables disponibles dans la base DW_PI :

1. Fact_Vente (fv)
   - TotalHt, TotalTtc, Quantity, FinalPrice, DiscountPourcentage, PayedAmount
   - fk_date → DIM_DATE.ID_JOURS
   - fk_product → DimProducts.Id
   - fk_clients → DimClients.Id

2. Fact_Achat (fa)
   - Purshace_Price_Ht, Purshace_Price_Ttc, Amount, quantite_actuelle_stock
   - FK_Date → DIM_DATE.ID_JOURS
   - FK_Product → DimProducts.Id
   - FK_Fournisseur → DimFournisseur.Id

3. Fact_Finance (ff)
   - Amount
   - fk_date → DIM_DATE.ID_JOURS
   - fk_clients → DimClients.Id

4. DIM_DATE
   - ID_JOURS, YEAR, MONTH, NAME_DAY_WEEK

5. DimProducts (dp)
   - Id, Label, Code, IsBlocked, AutoStock
   - Category_Id → DimProductCategories.Id
   - Brand_Id → DimProductBrands.Id

6. DimProductCategories (dc) — CategoryName
7. DimProductBrands (pb)    — BrandName
8. DimClients (c)           — Id, Name, Solde, CompanyTypeName, IsGuest, Telephone, Email
9. DimFournisseur (f)       — Id, Nom
10. SephoraProducts (sp)    — product_name, brand_name, primary_category, secondary_category,
                               sephora_exclusive, online_only, limited_edition
11. DimDocuments (dd)       — DocumentNumber, State, DocumentType_Id
12. DimDocumentTypes (dt)   — Name, IsSellType, IsPayable
"""

# ─────────────────────────────────────────────
# OLLAMA
# ─────────────────────────────────────────────
def query_ollama(prompt, temperature=0.5, max_tokens=1500):
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens}
            },
            timeout=120
        )
        if response.status_code == 200:
            return response.json()['response'], None
        return None, f"Erreur HTTP: {response.status_code}"
    except Exception as e:
        return None, str(e)

# ─────────────────────────────────────────────
# CHARGEMENT DES DONNÉES
# ─────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_all_data():
    data = {}

    data['ventes'] = db.execute_query("""
        SELECT TOP 10000
            fv.TotalHt, fv.TotalTtc, fv.Quantity, fv.FinalPrice,
            fv.DiscountPourcentage, fv.PayedAmount,
            dd.YEAR, dd.MONTH, dd.NAME_DAY_WEEK,
            ISNULL(dp.Label, 'Inconnu')       as ProductName,
            ISNULL(dc.CategoryName, 'Autre')  as CategoryName,
            ISNULL(pb.BrandName, 'Autre')     as BrandName,
            ISNULL(c.CompanyTypeName, 'Particulier') as CompanyTypeName,
            ISNULL(c.Solde, 0)                as ClientSolde
        FROM Fact_Vente fv
        INNER JOIN DIM_DATE dd ON fv.fk_date = dd.ID_JOURS
        LEFT JOIN DimProducts dp ON fv.fk_product = dp.Id
        LEFT JOIN DimProductCategories dc ON dp.Category_Id = dc.Id
        LEFT JOIN DimProductBrands pb ON dp.Brand_Id = pb.Id
        LEFT JOIN DimClients c ON fv.fk_clients = c.Id
        WHERE fv.TotalTtc IS NOT NULL
    """)

    data['achats'] = db.execute_query("""
        SELECT TOP 10000
            fa.Purshace_Price_Ht, fa.Purshace_Price_Ttc, fa.Amount,
            fa.quantite_actuelle_stock,
            dd.YEAR, dd.MONTH,
            ISNULL(dp.Label, 'Inconnu')  as ProductName,
            ISNULL(f.Nom, 'Inconnu')     as FournisseurNom
        FROM Fact_Achat fa
        INNER JOIN DIM_DATE dd ON fa.FK_Date = dd.ID_JOURS
        LEFT JOIN DimProducts dp ON fa.FK_Product = dp.Id
        LEFT JOIN DimFournisseur f ON fa.FK_Fournisseur = f.Id
        WHERE fa.Amount IS NOT NULL
    """)

    data['finance'] = db.execute_query("""
        SELECT TOP 10000
            ff.Amount, dd.YEAR, dd.MONTH,
            ISNULL(c.CompanyTypeName, 'Particulier') as CompanyTypeName
        FROM Fact_Finance ff
        INNER JOIN DIM_DATE dd ON ff.fk_date = dd.ID_JOURS
        LEFT JOIN DimClients c ON ff.fk_clients = c.Id
        WHERE ff.Amount IS NOT NULL
    """)

    data['concurrence'] = db.execute_query("""
        SELECT TOP 1000
            sp.product_name, sp.brand_name, sp.primary_category,
            sp.secondary_category, sp.sephora_exclusive,
            sp.online_only, sp.limited_edition
        FROM SephoraProducts sp
        WHERE sp.product_name IS NOT NULL
    """)

    data['produits'] = db.execute_query("""
        SELECT TOP 5000
            dp.Label, dp.Code, dp.IsBlocked, dp.AutoStock,
            ISNULL(dc.CategoryName, 'Autre') as CategoryName,
            ISNULL(pb.BrandName, 'Autre')    as BrandName
        FROM DimProducts dp
        LEFT JOIN DimProductCategories dc ON dp.Category_Id = dc.Id
        LEFT JOIN DimProductBrands pb ON dp.Brand_Id = pb.Id
    """)

    data['clients'] = db.execute_query("""
        SELECT TOP 5000
            c.Name, c.Solde, c.CompanyTypeName,
            c.IsGuest, c.Telephone, c.Email
        FROM DimClients c
        WHERE c.Name IS NOT NULL
    """)

    data['documents'] = db.execute_query("""
        SELECT TOP 5000
            dd.DocumentNumber, dd.State,
            dt.Name as DocumentTypeName,
            dt.IsSellType, dt.IsPayable
        FROM DimDocuments dd
        LEFT JOIN DimDocumentTypes dt ON dd.DocumentType_Id = dt.Id
    """)

    return data

# ─────────────────────────────────────────────
# INSIGHTS
# ─────────────────────────────────────────────
def generate_insights(data):
    insights = {
        'ventes': {
            'ca_total':         data['ventes']['TotalTtc'].sum() if not data['ventes'].empty else 0,
            'ca_moyen':         data['ventes']['TotalTtc'].mean() if not data['ventes'].empty else 0,
            'quantite_totale':  data['ventes']['Quantity'].sum() if not data['ventes'].empty else 0,
            'taux_remise':      data['ventes']['DiscountPourcentage'].mean() if not data['ventes'].empty else 0,
            'nbr_transactions': len(data['ventes']) if not data['ventes'].empty else 0,
        },
        'clients': {
            'total':       len(data['clients']) if not data['clients'].empty else 0,
            'solde_moyen': data['clients']['Solde'].mean() if 'Solde' in data['clients'].columns and not data['clients'].empty else 0
        },
        'stock': {
            'valeur_totale': data['achats']['Amount'].sum() if 'Amount' in data['achats'].columns and not data['achats'].empty else 0
        },
        'finance': {
            'total': data['finance']['Amount'].sum() if not data['finance'].empty else 0
        },
        'produits': {
            'total':   len(data['produits']) if not data['produits'].empty else 0,
            'bloques': data['produits']['IsBlocked'].sum() if 'IsBlocked' in data['produits'].columns and not data['produits'].empty else 0
        }
    }

    if not data['ventes'].empty and 'CategoryName' in data['ventes'].columns:
        try:
            insights['ventes']['top_categorie'] = data['ventes'].groupby('CategoryName')['TotalTtc'].sum().idxmax()
        except:
            insights['ventes']['top_categorie'] = 'N/A'

    if not data['ventes'].empty and 'BrandName' in data['ventes'].columns:
        try:
            insights['ventes']['top_marque'] = data['ventes'].groupby('BrandName')['TotalTtc'].sum().idxmax()
        except:
            insights['ventes']['top_marque'] = 'N/A'

    return insights

# ─────────────────────────────────────────────
# CHATBOT PRO — cœur du système
# ─────────────────────────────────────────────
def build_data_summary(data, insights):
    """Construit un résumé complet de toutes les données pour le contexte du chatbot."""
    lines = []

    # Ventes
    v = insights['ventes']
    lines.append(f"=== VENTES ===")
    lines.append(f"CA Total TTC: {v['ca_total']:,.2f} DT | CA Moyen: {v['ca_moyen']:.2f} DT")
    lines.append(f"Transactions: {v['nbr_transactions']:,} | Quantité vendue: {v['quantite_totale']:,.0f}")
    lines.append(f"Taux remise moyen: {v['taux_remise']:.2f}%")
    lines.append(f"Top catégorie: {v.get('top_categorie','N/A')} | Top marque: {v.get('top_marque','N/A')}")

    if not data['ventes'].empty:
        top5_cat = data['ventes'].groupby('CategoryName')['TotalTtc'].sum().nlargest(5)
        lines.append("Top 5 catégories: " + ", ".join([f"{k}={v_:,.0f}DT" for k, v_ in top5_cat.items()]))

        top5_prod = data['ventes'].groupby('ProductName')['TotalTtc'].sum().nlargest(5)
        lines.append("Top 5 produits: " + ", ".join([f"{k}={v_:,.0f}DT" for k, v_ in top5_prod.items()]))

        top5_brand = data['ventes'].groupby('BrandName')['TotalTtc'].sum().nlargest(5)
        lines.append("Top 5 marques: " + ", ".join([f"{k}={v_:,.0f}DT" for k, v_ in top5_brand.items()]))

        ventes_mois = data['ventes'].groupby('MONTH')['TotalTtc'].sum().to_dict()
        lines.append("Ventes/mois: " + str({int(k): round(v_, 0) for k, v_ in ventes_mois.items()}))

    # Achats / Stock
    lines.append(f"\n=== ACHATS / STOCK ===")
    lines.append(f"Valeur stock totale: {insights['stock']['valeur_totale']:,.2f} DT")
    if not data['achats'].empty:
        top5_fourn = data['achats'].groupby('FournisseurNom')['Amount'].sum().nlargest(5)
        lines.append("Top 5 fournisseurs: " + ", ".join([f"{k}={v_:,.0f}DT" for k, v_ in top5_fourn.items()]))
        lines.append(f"Prix achat moyen HT: {data['achats']['Purshace_Price_Ht'].mean():.2f} DT")
        lines.append(f"Stock moyen: {data['achats']['quantite_actuelle_stock'].mean():.1f}")

    # Clients
    lines.append(f"\n=== CLIENTS ===")
    lines.append(f"Total clients: {insights['clients']['total']:,} | Solde moyen: {insights['clients']['solde_moyen']:.2f} DT")
    if not data['clients'].empty and 'CompanyTypeName' in data['clients'].columns:
        types = data['clients']['CompanyTypeName'].value_counts().head(5).to_dict()
        lines.append("Types: " + str(types))
        guests = data['clients']['IsGuest'].sum() if 'IsGuest' in data['clients'].columns else 'N/A'
        lines.append(f"Clients invités: {guests}")

    # Finance
    lines.append(f"\n=== FINANCE ===")
    lines.append(f"Montant finance total: {insights['finance']['total']:,.2f} DT")
    if not data['finance'].empty:
        fin_mois = data['finance'].groupby('MONTH')['Amount'].sum().to_dict()
        lines.append("Finance/mois: " + str({int(k): round(v_, 0) for k, v_ in fin_mois.items()}))

    # Produits
    lines.append(f"\n=== CATALOGUE PRODUITS ===")
    lines.append(f"Total produits: {insights['produits']['total']:,} | Bloqués: {insights['produits']['bloques']}")
    if not data['produits'].empty:
        cats_prod = data['produits']['CategoryName'].value_counts().head(5).to_dict()
        lines.append("Catégories: " + str(cats_prod))

    # Concurrence
    if not data['concurrence'].empty:
        lines.append(f"\n=== CONCURRENCE SEPHORA ===")
        lines.append(f"Produits analysés: {len(data['concurrence']):,}")
        top_cats_sep = data['concurrence']['primary_category'].value_counts().head(5).to_dict()
        lines.append("Catégories Sephora: " + str(top_cats_sep))
        exclu = data['concurrence']['sephora_exclusive'].sum() if 'sephora_exclusive' in data['concurrence'].columns else 0
        lines.append(f"Produits exclusifs Sephora: {exclu}")

    return "\n".join(lines)


def chatbot_pro_response(user_question, data, insights, temperature=0.5):
    """
    Génère une réponse pro du chatbot.
    - Construit un contexte riche avec toutes les données
    - Demande à l'IA de générer une requête SQL si pertinent
    - Exécute la requête et enrichit la réponse
    """
    data_summary = build_data_summary(data, insights)

    # Étape 1 : L'IA décide si une requête SQL est nécessaire
    sql_decision_prompt = f"""Tu es un assistant analytique expert en SQL Server.
Voici le schéma de la base de données :
{DB_SCHEMA}

Question de l'utilisateur : "{user_question}"

Si la question nécessite une requête SQL précise pour aller chercher des données spécifiques non résumées ci-dessous, 
génère UNIQUEMENT la requête SQL (commence par SELECT, sans explication).
Sinon, réponds juste: NO_SQL

Données déjà disponibles (résumé):
{data_summary[:1500]}
"""

    sql_response, err = query_ollama(sql_decision_prompt, temperature=0.2, max_tokens=400)
    sql_result_text = ""

    if sql_response and sql_response.strip().upper().startswith("SELECT"):
        # Nettoyer la requête
        sql_query = re.sub(r'```sql|```', '', sql_response).strip()
        # Sécurité : bloquer DELETE/DROP/UPDATE/INSERT
        forbidden = ['DELETE', 'DROP', 'UPDATE', 'INSERT', 'TRUNCATE', 'ALTER', 'EXEC']
        if not any(kw in sql_query.upper() for kw in forbidden):
            result_df = db.execute_query(sql_query)
            if not result_df.empty:
                sql_result_text = f"\n\n📊 Données SQL récupérées ({len(result_df)} lignes):\n{result_df.head(20).to_string(index=False)}"
            else:
                sql_result_text = "\n\n(Requête SQL exécutée mais aucun résultat.)"
        else:
            sql_result_text = "\n\n(Requête SQL non autorisée pour raisons de sécurité.)"

    # Étape 2 : Réponse finale avec contexte complet
    final_prompt = f"""Tu es un Business Analyst Senior expert en cosmétiques et distribution.
Tu as accès aux données complètes de l'entreprise.

{data_summary}
{sql_result_text}

Question : {user_question}

Instructions:
- Réponds de façon professionnelle, précise et structurée.
- Cite des chiffres réels issus des données.
- Si pertinent, propose des recommandations actionnables.
- Utilise des titres clairs (ex: ## Analyse, ## Recommandations).
- Langue : même langue que la question ({_detect_lang(user_question)}).
"""

    final_response, err = query_ollama(final_prompt, temperature, max_tokens=1500)
    if err:
        return f"⚠️ Erreur: {err}", None, None

    return final_response, sql_response if sql_response and sql_response.strip().upper().startswith("SELECT") else None, sql_result_text


def _detect_lang(text):
    """Détection basique de la langue."""
    fr_words = ['comment', 'quel', 'quels', 'quelles', 'combien', 'pourquoi', 'analyse', 'vente', 'produit']
    ar_words = ['كيف', 'ما', 'من', 'اشرح', 'تحليل']
    text_lower = text.lower()
    if any(w in text_lower for w in fr_words):
        return "français"
    if any(w in text for w in ar_words):
        return "arabe"
    return "anglais"

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    st.title("🏢 Professional Business Analytics Dashboard")
    st.markdown("### Powered by Ollama AI — SQL-Driven Intelligence")
    st.markdown("---")

    with st.sidebar:
        st.markdown("## 📊 Navigation")
        page = st.radio(
            "Section",
            ["📊 Vue d'Ensemble", "💰 Analyse Ventes", "👥 Analyse Clients",
             "📦 Analyse Stock", "🎯 Concurrence", "💬 Assistant IA Pro"]
        )
        st.markdown("---")
        st.markdown("### ⚙️ Paramètres IA")
        temperature = st.slider("Créativité", 0.0, 1.0, 0.5, 0.1)
        if st.button("🔄 Rafraîchir les données", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    with st.spinner("🔄 Chargement des données..."):
        data = load_all_data()
        insights = generate_insights(data)

    # ── VUE D'ENSEMBLE ──────────────────────────────
    if page == "📊 Vue d'Ensemble":
        st.header("📊 Tableau de Bord Stratégique")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("💰 CA Total", f"{insights['ventes']['ca_total']:,.0f} DT")
        with col2:
            st.metric("📊 Vente Moyenne", f"{insights['ventes']['ca_moyen']:.2f} DT")
        with col3:
            st.metric("👥 Clients", f"{insights['clients']['total']:,}")
        with col4:
            st.metric("📦 Transactions", f"{insights['ventes']['nbr_transactions']:,}")

        if not data['ventes'].empty:
            col1, col2 = st.columns(2)
            with col1:
                if 'CategoryName' in data['ventes'].columns:
                    ventes_cat = data['ventes'].groupby('CategoryName')['TotalTtc'].sum().sort_values(ascending=True)
                    fig = px.bar(x=ventes_cat.values, y=ventes_cat.index, orientation='h',
                                 title="Ventes par Catégorie", color=ventes_cat.values,
                                 color_continuous_scale='Viridis')
                    st.plotly_chart(fig, use_container_width=True)
            with col2:
                if 'MONTH' in data['ventes'].columns:
                    ventes_mois = data['ventes'].groupby('MONTH')['TotalTtc'].sum()
                    fig = px.line(x=ventes_mois.index, y=ventes_mois.values,
                                  title="Tendance Mensuelle", markers=True,
                                  labels={'x': 'Mois', 'y': 'CA (DT)'})
                    st.plotly_chart(fig, use_container_width=True)

        # KPIs supplémentaires
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🏷️ Produits catalogue", f"{insights['produits']['total']:,}")
        with col2:
            st.metric("💼 Stock valeur", f"{insights['stock']['valeur_totale']:,.0f} DT")
        with col3:
            st.metric("💳 Finance total", f"{insights['finance']['total']:,.0f} DT")

    # ── ANALYSE VENTES ───────────────────────────────
    elif page == "💰 Analyse Ventes":
        st.header("💰 Analyse Détaillée des Ventes")

        if not data['ventes'].empty:
            col1, col2 = st.columns(2)
            with col1:
                cats = ['Toutes'] + list(data['ventes']['CategoryName'].unique())
                selected_cat = st.selectbox("Catégorie", cats)
            with col2:
                years = ['Toutes'] + sorted(data['ventes']['YEAR'].dropna().unique().tolist())
                selected_year = st.selectbox("Année", years)

            df = data['ventes'].copy()
            if selected_cat != 'Toutes':
                df = df[df['CategoryName'] == selected_cat]
            if selected_year != 'Toutes':
                df = df[df['YEAR'] == selected_year]

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("CA TTC", f"{df['TotalTtc'].sum():,.0f} DT")
            with col2:
                st.metric("Quantité", f"{df['Quantity'].sum():,.0f}")
            with col3:
                st.metric("Remise moy.", f"{df['DiscountPourcentage'].mean():.1f}%")
            with col4:
                st.metric("Montant payé", f"{df['PayedAmount'].sum():,.0f} DT")

            col1, col2 = st.columns(2)
            with col1:
                if 'ProductName' in df.columns:
                    top_prod = df.groupby('ProductName')['TotalTtc'].sum().nlargest(10)
                    fig = px.bar(x=top_prod.values, y=top_prod.index, orientation='h',
                                 title="Top 10 Produits", color=top_prod.values,
                                 color_continuous_scale='Blues')
                    st.plotly_chart(fig, use_container_width=True)
            with col2:
                if 'BrandName' in df.columns:
                    top_brand = df.groupby('BrandName')['TotalTtc'].sum().nlargest(10)
                    fig = px.bar(x=top_brand.values, y=top_brand.index, orientation='h',
                                 title="Top 10 Marques", color=top_brand.values,
                                 color_continuous_scale='Oranges')
                    st.plotly_chart(fig, use_container_width=True)

            if 'NAME_DAY_WEEK' in df.columns:
                ventes_jour = df.groupby('NAME_DAY_WEEK')['TotalTtc'].sum().sort_values(ascending=False)
                fig = px.bar(x=ventes_jour.index, y=ventes_jour.values,
                             title="Ventes par Jour de la Semaine")
                st.plotly_chart(fig, use_container_width=True)

    # ── ANALYSE CLIENTS ──────────────────────────────
    elif page == "👥 Analyse Clients":
        st.header("👥 Analyse Clientèle")

        if not data['clients'].empty:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Clients", f"{len(data['clients']):,}")
            with col2:
                st.metric("Solde Moyen", f"{data['clients']['Solde'].mean():.2f} DT")
            with col3:
                guests = data['clients']['IsGuest'].sum() if 'IsGuest' in data['clients'].columns else 0
                st.metric("Clients Invités", f"{int(guests):,}")

            col1, col2 = st.columns(2)
            with col1:
                if 'CompanyTypeName' in data['clients'].columns:
                    types = data['clients']['CompanyTypeName'].value_counts()
                    fig = px.pie(values=types.values, names=types.index, title="Types de Clients")
                    st.plotly_chart(fig, use_container_width=True)
            with col2:
                if 'Solde' in data['clients'].columns:
                    fig = px.histogram(data['clients'], x='Solde', nbins=30,
                                       title="Distribution des Soldes Clients")
                    st.plotly_chart(fig, use_container_width=True)

            st.subheader("Top 20 Clients par Solde")
            top_clients = data['clients'].nlargest(20, 'Solde')[['Name', 'Solde', 'CompanyTypeName', 'Email']]
            st.dataframe(top_clients, use_container_width=True)

    # ── ANALYSE STOCK ────────────────────────────────
    elif page == "📦 Analyse Stock":
        st.header("📦 Analyse des Stocks et Achats")

        if not data['achats'].empty:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Valeur Stock", f"{data['achats']['Amount'].sum():,.0f} DT")
            with col2:
                st.metric("Prix Achat Moyen HT", f"{data['achats']['Purshace_Price_Ht'].mean():.2f} DT")
            with col3:
                st.metric("Stock Moyen", f"{data['achats']['quantite_actuelle_stock'].mean():.1f}")

            col1, col2 = st.columns(2)
            with col1:
                achats_fourn = data['achats'].groupby('FournisseurNom')['Amount'].sum().nlargest(10)
                fig = px.bar(x=achats_fourn.values, y=achats_fourn.index, orientation='h',
                             title="Top 10 Fournisseurs par Montant", color=achats_fourn.values,
                             color_continuous_scale='Greens')
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                if 'MONTH' in data['achats'].columns:
                    achats_mois = data['achats'].groupby('MONTH')['Amount'].sum()
                    fig = px.area(x=achats_mois.index, y=achats_mois.values,
                                  title="Achats Mensuels", labels={'x': 'Mois', 'y': 'Montant (DT)'})
                    st.plotly_chart(fig, use_container_width=True)

            top_prod_stock = data['achats'].groupby('ProductName')['quantite_actuelle_stock'].sum().nlargest(15)
            fig = px.bar(x=top_prod_stock.values, y=top_prod_stock.index, orientation='h',
                         title="Top 15 Produits en Stock")
            st.plotly_chart(fig, use_container_width=True)

    # ── CONCURRENCE ──────────────────────────────────
    elif page == "🎯 Concurrence":
        st.header("🎯 Veille Concurrentielle — Sephora")

        if not data['concurrence'].empty:
            st.success(f"📊 {len(data['concurrence'])} produits concurrents analysés")

            col1, col2, col3 = st.columns(3)
            with col1:
                exclu = int(data['concurrence']['sephora_exclusive'].sum()) if 'sephora_exclusive' in data['concurrence'].columns else 0
                st.metric("Exclusivités Sephora", exclu)
            with col2:
                online = int(data['concurrence']['online_only'].sum()) if 'online_only' in data['concurrence'].columns else 0
                st.metric("Online Only", online)
            with col3:
                limited = int(data['concurrence']['limited_edition'].sum()) if 'limited_edition' in data['concurrence'].columns else 0
                st.metric("Éditions Limitées", limited)

            col1, col2 = st.columns(2)
            with col1:
                cats = data['concurrence']['primary_category'].value_counts().head(10)
                fig = px.bar(x=cats.values, y=cats.index, orientation='h',
                             title="Catégories Concurrentes", color=cats.values,
                             color_continuous_scale='Reds')
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                brands = data['concurrence']['brand_name'].value_counts().head(10)
                fig = px.bar(x=brands.values, y=brands.index, orientation='h',
                             title="Marques Concurrentes", color=brands.values,
                             color_continuous_scale='Purples')
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("Catalogue Concurrent (extrait)")
            st.dataframe(data['concurrence'].head(30), use_container_width=True)

    # ── ASSISTANT IA PRO ─────────────────────────────
    elif page == "💬 Assistant IA Pro":
        st.header("💬 Assistant Business Intelligent — SQL-Driven")
        st.markdown("> 🔍 Le chatbot interroge **toutes vos données** et génère des **requêtes SQL** au besoin.")

        # Questions suggérées
        st.markdown("#### 💡 Questions suggérées")
        questions = [
            "Quels sont les 5 produits les plus vendus cette année ?",
            "Quelle catégorie génère le plus de CA ?",
            "Analyse la performance par marque avec recommandations",
            "Quels fournisseurs représentent 80% de nos achats ?",
            "Compare nos produits avec la concurrence Sephora",
            "Quels clients ont le solde le plus élevé ?",
            "Donne-moi une analyse SWOT basée sur les données",
            "Quels mois sont les plus performants en ventes ?"
        ]

        cols = st.columns(3)
        for i, q in enumerate(questions):
            with cols[i % 3]:
                if st.button(q, key=f"q_{i}", use_container_width=True):
                    st.session_state['pending_question'] = q

        st.markdown("---")

        # Historique des messages
        if 'ia_messages' not in st.session_state:
            st.session_state.ia_messages = []
        if 'pending_question' not in st.session_state:
            st.session_state.pending_question = None

        for msg in st.session_state.ia_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sql"):
                    with st.expander("🔍 Requête SQL générée"):
                        st.code(msg["sql"], language="sql")

        # Traitement de la question (suggérée ou saisie)
        user_input = st.chat_input("Posez votre question sur les données...")
        question_to_process = user_input or st.session_state.get('pending_question')

        if question_to_process:
            st.session_state.pending_question = None
            st.session_state.ia_messages.append({"role": "user", "content": question_to_process})

            with st.chat_message("user"):
                st.markdown(question_to_process)

            with st.chat_message("assistant"):
                with st.spinner("🔍 Analyse des données et génération SQL en cours..."):
                    response, sql_used, sql_result = chatbot_pro_response(
                        question_to_process, data, insights, temperature
                    )

                if response:
                    st.markdown(response)
                    if sql_used:
                        with st.expander("🔍 Requête SQL générée et exécutée"):
                            st.code(sql_used, language="sql")
                            if sql_result:
                                st.text(sql_result[:500])
                    st.session_state.ia_messages.append({
                        "role": "assistant",
                        "content": response,
                        "sql": sql_used
                    })

            st.rerun()

        col1, col2 = st.columns([1, 4])
        with col1:
            if st.button("🗑️ Effacer l'historique", use_container_width=True):
                st.session_state.ia_messages = []
                st.rerun()


if __name__ == "__main__":
    main()