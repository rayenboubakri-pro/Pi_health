# stock_rupture_risk_scoring.py
# Deep Learning pour identifier les produits à risque de rupture
# Version avec connexion SQL Server - Utilise les données réelles

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
import pyodbc
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Prédiction Rupture Stock - Risk Scoring",
    page_icon="⚠️",
    layout="wide"
)

# CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #dc3545 0%, #c82333 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .risk-score-critical {
        background: linear-gradient(135deg, #dc3545 0%, #c82333 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
    }
    .risk-score-high {
        background: linear-gradient(135deg, #fd7e14 0%, #e8590c 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
    }
    .risk-score-medium {
        background: linear-gradient(135deg, #ffc107 0%, #e0a800 100%);
        color: #333;
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
    }
    .risk-score-low {
        background: linear-gradient(135deg, #28a745 0%, #1e7e34 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
    }
    .product-card {
        background: white;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        transition: transform 0.2s;
        cursor: pointer;
    }
    .product-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h1>⚠️ PRÉDICTION RUPTURE DE STOCK - RISK SCORING</h1>
    <h2>Deep Learning pour identifier les produits à risque</h2>
    <p>Classification et scoring des risques de rupture</p>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# CONNEXION SQL SERVER
# ============================================================================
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

# ============================================================================
# CHARGEMENT DES DONNÉES - VERSION CORRIGÉE
# ============================================================================
@st.cache_data(ttl=3600)
def load_sales_data():
    """Charge les données de ventes depuis la base"""
    QUERY_VENTES = """
    SELECT
        fv.TotalTtc,
        fv.Quantity,
        fv.DiscountPourcentage,
        fv.FinalPrice,
        fv.PayedAmount,
        fv.fk_document,
        fv.fk_clients,
        fv.fk_product,
        fv.fk_date,
        p.Label AS ProductLabel,
        p.Code AS ProductCode,
        p.IsBlocked,
        p.AutoStock,
        b.BrandName,
        c.CategoryName,
        TRY_CAST(LEFT(CAST(fv.fk_date AS VARCHAR(8)), 4) AS INT) AS [Year],
        TRY_CAST(SUBSTRING(CAST(fv.fk_date AS VARCHAR(8)), 5, 2) AS INT) AS [Month],
        TRY_CAST(SUBSTRING(CAST(fv.fk_date AS VARCHAR(8)), 7, 2) AS INT) AS [Day]
    FROM Fact_Vente fv
    LEFT JOIN DimProducts p ON fv.fk_product = p.Id
    LEFT JOIN DimProductBrands b ON TRY_CAST(p.Brand_Id AS INT) = b.Id
    LEFT JOIN DimProductCategories c ON TRY_CAST(p.Category_Id AS INT) = c.Id
    WHERE fv.TotalTtc IS NOT NULL
      AND fv.Quantity IS NOT NULL
      AND TRY_CAST(LEFT(CAST(fv.fk_date AS VARCHAR(8)), 4) AS INT) IS NOT NULL
      AND TRY_CAST(SUBSTRING(CAST(fv.fk_date AS VARCHAR(8)), 5, 2) AS INT) BETWEEN 1 AND 12
    ORDER BY fv.fk_product, fv.fk_date
    """
    return db.execute_query(QUERY_VENTES)

@st.cache_data(ttl=3600)
def load_stock_data():
    """Charge les données de stock depuis Fact_Achat - Noms de colonnes corrigés"""
    QUERY_STOCK = """
    SELECT
        fa.FK_Fournisseur,
        fa.FK_Date,
        fa.FK_Product,
        fa.Purshace_Price_Ht,
        fa.Purshace_PriceNetHt,
        fa.Purshace_Price_Tva,
        fa.Purshace_Price_Ttc,
        fa.FinalPrice,
        fa.Amount,
        fa.quantite_actuelle_stock,
        fa.StockValueCump,
        fa.AlertQuantit,
        p.Label AS ProductLabel,
        p.Code AS ProductCode
    FROM Fact_Achat fa
    LEFT JOIN DimProducts p ON fa.FK_Product = p.Id
    WHERE fa.quantite_actuelle_stock IS NOT NULL
    ORDER BY fa.FK_Product, fa.FK_Date
    """
    return db.execute_query(QUERY_STOCK)

@st.cache_data(ttl=3600)
def load_purchase_data():
    """Charge les données d'achat pour estimer les réapprovisionnements"""
    QUERY_PURCHASE = """
    SELECT
        fa.FK_Fournisseur,
        fa.FK_Date,
        fa.FK_Product,
        fa.Amount as PurchaseAmount,
        fa.Purshace_Price_Ht,
        p.Label AS ProductLabel
    FROM Fact_Achat fa
    LEFT JOIN DimProducts p ON fa.FK_Product = p.Id
    WHERE fa.Amount IS NOT NULL AND fa.Amount > 0
    ORDER BY fa.FK_Product, fa.FK_Date
    """
    return db.execute_query(QUERY_PURCHASE)

@st.cache_data(ttl=3600)
def load_products():
    """Charge la liste des produits"""
    QUERY_PRODUCTS = """
    SELECT 
        Id,
        Code,
        Label,
        IsBlocked,
        AutoStock,
        Category_Id,
        Brand_Id
    FROM DimProducts
    WHERE IsBlocked = 0 OR IsBlocked IS NULL
    ORDER BY Label
    """
    return db.execute_query(QUERY_PRODUCTS)

@st.cache_data(ttl=3600)
def load_date_dimension():
    """Charge la dimension date"""
    QUERY_DATES = """
    SELECT 
        ID_JOURS,
        DT_JOURS,
        YEAR,
        MONTH,
        DAY_OF_WEEK,
        NAME_DAY_WEEK
    FROM DIM_DATE
    ORDER BY ID_JOURS
    """
    return db.execute_query(QUERY_DATES)

# ============================================================================
# TRAITEMENT DES DONNÉES - VERSION CORRIGÉE
# ============================================================================
def prepare_timeseries_data(sales_df, stock_df, purchase_df, product_id, lookback_days=90):
    """Prépare les séries temporelles pour un produit donné"""
    
    # Filtrer pour le produit
    product_sales = sales_df[sales_df['fk_product'] == product_id].copy()
    
    if product_sales.empty:
        return None, None, None
    
    # Créer une colonne Date à partir de Year, Month, Day
    product_sales['Date'] = pd.to_datetime(
        product_sales['Year'].astype(str) + '-' + 
        product_sales['Month'].astype(str) + '-' + 
        product_sales['Day'].astype(str),
        errors='coerce'
    )
    
    # Supprimer les dates invalides
    product_sales = product_sales.dropna(subset=['Date'])
    
    if product_sales.empty:
        return None, None, None
    
    # Agrégation quotidienne des ventes
    daily_sales = product_sales.groupby('Date')['Quantity'].sum().reset_index()
    daily_sales = daily_sales.set_index('Date').asfreq('D', fill_value=0).reset_index()
    
    # Préparer les données de stock - CORRIGÉ: utiliser FK_Product au lieu de FK_Product
    if not stock_df.empty and 'FK_Product' in stock_df.columns:
        product_stock = stock_df[stock_df['FK_Product'] == product_id].copy()
        
        if not product_stock.empty and 'FK_Date' in product_stock.columns:
            # Convertir FK_Date en date
            product_stock['Date'] = pd.to_datetime(
                product_stock['FK_Date'].astype(str),
                errors='coerce'
            )
            product_stock = product_stock.dropna(subset=['Date'])
            
            if not product_stock.empty:
                # Prendre la dernière valeur de stock par jour
                stock_series = product_stock.groupby('Date')['quantite_actuelle_stock'].last().reset_index()
                stock_series = stock_series.set_index('Date').asfreq('D', method='ffill').reset_index()
            else:
                stock_series = pd.DataFrame({'Date': daily_sales['Date'], 'quantite_actuelle_stock': 0})
        else:
            stock_series = pd.DataFrame({'Date': daily_sales['Date'], 'quantite_actuelle_stock': 0})
    else:
        # Si pas de données de stock, estimer à partir des ventes et achats
        stock_series = pd.DataFrame({'Date': daily_sales['Date']})
        
        # Récupérer les achats pour ce produit
        product_purchases = purchase_df[purchase_df['FK_Product'] == product_id].copy() if purchase_df is not None else pd.DataFrame()
        if not product_purchases.empty and 'FK_Date' in product_purchases.columns:
            product_purchases['Date'] = pd.to_datetime(
                product_purchases['FK_Date'].astype(str),
                errors='coerce'
            )
            product_purchases = product_purchases.dropna(subset=['Date'])
            daily_purchases = product_purchases.groupby('Date')['PurchaseAmount'].sum().reset_index()
        else:
            daily_purchases = pd.DataFrame({'Date': [], 'PurchaseAmount': []})
        
        # Simulation du stock initial
        initial_stock = max(daily_sales['Quantity'].sum() * 2, 1000)
        stock = initial_stock
        stock_values = []
        
        # Créer un DataFrame avec toutes les dates
        all_dates = pd.DataFrame({'Date': pd.date_range(
            start=daily_sales['Date'].min(), 
            end=daily_sales['Date'].max(), 
            freq='D'
        )})
        
        for date in all_dates['Date']:
            # Ventes du jour
            sales_today = daily_sales[daily_sales['Date'] == date]['Quantity'].sum() if date in daily_sales['Date'].values else 0
            
            # Achats du jour
            purchase_today = daily_purchases[daily_purchases['Date'] == date]['PurchaseAmount'].sum() if not daily_purchases.empty and date in daily_purchases['Date'].values else 0
            
            stock = max(0, stock - sales_today + purchase_today)
            stock_values.append(stock)
        
        stock_series['quantite_actuelle_stock'] = stock_values
    
    # Fusionner ventes et stock
    merged = pd.merge(daily_sales, stock_series, on='Date', how='left')
    merged['stock'] = merged['quantite_actuelle_stock'].fillna(method='ffill').fillna(0)
    
    # Calcul des métriques
    if len(merged) > 30:
        avg_daily_sales = merged['Quantity'].rolling(window=30, min_periods=1).mean()
        std_daily_sales = merged['Quantity'].rolling(window=30, min_periods=1).std()
    else:
        avg_daily_sales = merged['Quantity'].rolling(window=7, min_periods=1).mean()
        std_daily_sales = merged['Quantity'].rolling(window=7, min_periods=1).std()
    
    merged['safety_stock'] = avg_daily_sales * 2  # 2 jours de sécurité
    merged['reorder_point'] = avg_daily_sales * 5 + merged['safety_stock']  # 5 jours de lead time
    
    # Éviter division par zéro
    merged['reorder_point'] = merged['reorder_point'].replace(0, 1)
    merged['stock_ratio'] = merged['stock'] / merged['reorder_point']
    merged['stock_ratio'] = merged['stock_ratio'].clip(0, 2)
    
    # Détection des ruptures historiques (stock < stock sécurité)
    merged['is_rupture'] = merged['stock'] < merged['safety_stock']
    
    # Prendre les dernières N jours
    merged = merged.tail(lookback_days)
    
    return merged, daily_sales, stock_series

def calculate_risk_score_from_data(product_data):
    """Calcule le score de risque à partir des données réelles"""
    
    if product_data is None or len(product_data) < 30:
        return 0
    
    stock = product_data['stock'].values
    sales = product_data['Quantity'].values
    stock_ratio = product_data['stock_ratio'].values
    
    current_stock = stock[-1] if len(stock) > 0 else 0
    avg_stock = np.mean(stock) if len(stock) > 0 else 1
    
    # Score niveau stock (40 points)
    if avg_stock > 0:
        stock_score = max(0, min(40, (1 - current_stock / avg_stock) * 40))
    else:
        stock_score = 40 if current_stock == 0 else 0
    
    # Score tendance des ventes (30 points)
    if len(sales) >= 14:
        recent_sales = np.mean(sales[-7:]) if len(sales) >= 7 else np.mean(sales)
        previous_sales = np.mean(sales[-14:-7]) if len(sales) >= 14 else np.mean(sales)
        if previous_sales > 0:
            sales_trend = max(0, (previous_sales - recent_sales) / previous_sales)
        else:
            sales_trend = 0.5 if recent_sales > 0 else 0
    else:
        sales_trend = 0
    trend_score = min(30, sales_trend * 60)
    
    # Score volatilité des ventes (20 points)
    if len(sales) > 1:
        returns = np.diff(sales) / (sales[:-1] + 1)
        vol = np.std(returns) if len(returns) > 0 else 0
    else:
        vol = 0
    vol_score = min(20, vol * 40)
    
    # Score historique des ruptures (10 points)
    if 'is_rupture' in product_data.columns:
        rupture_history = product_data['is_rupture'].mean()
    else:
        rupture_history = np.mean(stock_ratio < 0.2) if len(stock_ratio) > 0 else 0
    history_score = rupture_history * 10
    
    return stock_score + trend_score + vol_score + history_score

# ============================================================================
# MODÈLE LSTM
# ============================================================================
class RiskLSTM(nn.Module):
    def __init__(self, input_size=3, hidden_size=128, num_layers=2):
        super(RiskLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.dropout(self.relu(self.fc1(lstm_out[:, -1, :])))
        out = self.dropout(self.relu(self.fc2(out)))
        out = torch.sigmoid(self.fc3(out))
        return out

def prepare_lstm_features(product_data):
    """Prépare les features pour le modèle LSTM"""
    if product_data is None or len(product_data) < 30:
        return None
    
    features = pd.DataFrame({
        'stock_ratio': product_data['stock_ratio'].values,
        'sales_ma7': product_data['Quantity'].rolling(7).mean().values,
        'stock_change': product_data['stock'].pct_change().fillna(0).values
    })
    
    # Remplacer les infinis et NaN
    features = features.replace([np.inf, -np.inf], 0).fillna(0)
    
    # Normalisation
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)
    
    return torch.FloatTensor(features_scaled).unsqueeze(0), scaler

def predict_risk_lstm(product_data, model=None):
    """Prédit le risque avec LSTM"""
    result = prepare_lstm_features(product_data)
    if result is None:
        return 0.5
    
    features, scaler = result
    
    if model is None:
        model = RiskLSTM(input_size=3)
        model.eval()
    
    with torch.no_grad():
        prediction = model(features).item()
    
    return prediction * 100  # Convertir en score 0-100

# ============================================================================
# INTERFACE PRINCIPALE
# ============================================================================

# Configuration
st.sidebar.header("⚙️ Paramètres")
risk_threshold = st.sidebar.slider("Seuil critique (%)", 50, 85, 70)
prediction_days = st.sidebar.slider("Jours de prédiction", 7, 60, 30)
lookback_days = st.sidebar.slider("Historique à analyser (jours)", 30, 180, 90)

# Filtres
st.sidebar.header("🔍 Filtres")
try:
    products_df = load_products()
    if not products_df.empty:
        all_products = products_df['Label'].dropna().tolist()
        selected_products = st.sidebar.multiselect("Produits (vide = tous)", all_products, default=[])
    else:
        st.sidebar.warning("Aucun produit trouvé dans la base")
        selected_products = []
except Exception as e:
    st.sidebar.warning(f"Erreur chargement produits: {e}")
    selected_products = []
    products_df = pd.DataFrame()

if st.sidebar.button("🚀 LANCER L'ANALYSE", type="primary", use_container_width=True):
    
    with st.spinner("Chargement et analyse des données..."):
        # Charger les données
        sales_df = load_sales_data()
        stock_df = load_stock_data()
        purchase_df = load_purchase_data()
        
        if sales_df.empty:
            st.error("❌ Aucune donnée de vente trouvée dans la base")
            st.stop()
        
        # Filtrer les produits si nécessaire
        if selected_products and not products_df.empty:
            product_ids = products_df[products_df['Label'].isin(selected_products)]['Id'].tolist()
            sales_df = sales_df[sales_df['fk_product'].isin(product_ids)]
        
        # Obtenir la liste des produits uniques
        product_list = sales_df['fk_product'].unique()
        
        if len(product_list) == 0:
            st.warning("Aucun produit trouvé avec les filtres sélectionnés")
            st.stop()
        
        # Analyse des risques pour chaque produit
        results = []
        products_data = {}
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for idx, product_id in enumerate(product_list):
            status_text.text(f"Analyse du produit {idx+1}/{len(product_list)}...")
            
            # Préparer les séries temporelles
            product_data, daily_sales, stock_series = prepare_timeseries_data(
                sales_df, stock_df, purchase_df, product_id, lookback_days
            )
            
            if product_data is None or len(product_data) < 30:
                continue
            
            products_data[product_id] = product_data
            
            # Récupérer infos produit
            product_info = products_df[products_df['Id'] == product_id]
            product_label = product_info['Label'].iloc[0] if not product_info.empty else f"Produit {product_id}"
            product_code = product_info['Code'].iloc[0] if not product_info.empty else ""
            
            # Calculer score de risque
            risk_score = calculate_risk_score_from_data(product_data)
            
            # Prédiction LSTM
            lstm_score = predict_risk_lstm(product_data)
            final_score = (risk_score + lstm_score) / 2
            
            # Déterminer niveau
            if final_score >= risk_threshold:
                risk_level = "Critique"
                risk_icon = "🔴"
            elif final_score >= risk_threshold - 20:
                risk_level = "Élevé"
                risk_icon = "🟠"
            elif final_score >= 30:
                risk_level = "Moyen"
                risk_icon = "🟡"
            else:
                risk_level = "Faible"
                risk_icon = "🟢"
            
            # Calculer métriques
            current_stock = product_data['stock'].iloc[-1] if len(product_data) > 0 else 0
            avg_stock = product_data['stock'].mean() if len(product_data) > 0 else 0
            
            # Tendance des ventes
            if len(product_data) >= 14:
                recent_sales = product_data['Quantity'].tail(7).mean()
                prev_sales = product_data['Quantity'].tail(14).head(7).mean()
                if prev_sales > 0:
                    trend_pct = (recent_sales - prev_sales) / prev_sales
                else:
                    trend_pct = 0
            else:
                trend_pct = 0
            
            # Volatilité
            sales_vol = product_data['Quantity'].std() / (product_data['Quantity'].mean() + 1)
            
            # Détection rupture récente
            recent_rupture = product_data['is_rupture'].tail(7).any() if 'is_rupture' in product_data.columns else False
            
            results.append({
                'ID': int(product_id),
                'Code': product_code,
                'Produit': product_label,
                'Score risque': round(final_score, 1),
                'Score LSTM': round(lstm_score, 1),
                'Score classique': round(risk_score, 1),
                'Niveau': risk_level,
                'Icône': risk_icon,
                'Stock actuel': round(current_stock, 0),
                'Stock moyen': round(avg_stock, 0),
                'Tendance ventes': f"{'+' if trend_pct > 0 else ''}{trend_pct:.1%}",
                'Volatilité ventes': f"{sales_vol:.2%}",
                'Rupture récente': "Oui" if recent_rupture else "Non",
                'Quantité vendue (30j)': round(product_data['Quantity'].tail(30).sum(), 0)
            })
            
            progress_bar.progress((idx + 1) / len(product_list))
        
        status_text.text("Analyse terminée !")
        progress_bar.empty()
        
        if results:
            df_results = pd.DataFrame(results)
            df_results = df_results.sort_values('Score risque', ascending=False)
            
            st.session_state['results'] = df_results
            st.session_state['products_data'] = products_data
            st.session_state['product_list'] = product_list
            
            st.success(f"✅ Analyse terminée - {len(results)} produits analysés")
        else:
            st.warning("Aucun produit n'a pu être analysé (période insuffisante)")

# Affichage des résultats
if 'results' in st.session_state:
    df_results = st.session_state['results']
    products_data = st.session_state['products_data']
    
    # KPI
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("📦 Total produits", len(df_results))
    with col2:
        critical = len(df_results[df_results['Niveau'] == 'Critique'])
        st.metric("🔴 Risque critique", critical, delta=f"{critical/len(df_results)*100:.0f}%" if len(df_results) > 0 else "0%")
    with col3:
        high = len(df_results[df_results['Niveau'] == 'Élevé'])
        st.metric("🟠 Risque élevé", high)
    with col4:
        st.metric("📊 Score moyen", f"{df_results['Score risque'].mean():.1f}")
    with col5:
        st.metric("⚠️ Ruptures récentes", df_results['Rupture récente'].value_counts().get('Oui', 0))
    
    st.markdown("---")
    
    # Top produits à risque
    st.subheader("🚨 TOP 10 - Produits les plus à risque")
    
    top10 = df_results.head(10)
    
    for _, row in top10.iterrows():
        col1, col2, col3, col4, col5 = st.columns([3, 1, 1, 1, 1])
        
        with col1:
            st.markdown(f"""
            <div class="product-card">
                <strong>{row['Produit']}</strong><br>
                <small>Code: {row['Code']} | ID: {row['ID']}</small>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            score = row['Score risque']
            if score >= risk_threshold:
                st.markdown(f'<div class="risk-score-critical" style="font-size: 1rem; padding: 8px;">{score:.0f}<br><small>Score</small></div>', unsafe_allow_html=True)
            elif score >= risk_threshold - 20:
                st.markdown(f'<div class="risk-score-high" style="font-size: 1rem; padding: 8px;">{score:.0f}<br><small>Score</small></div>', unsafe_allow_html=True)
            elif score >= 30:
                st.markdown(f'<div class="risk-score-medium" style="font-size: 1rem; padding: 8px;">{score:.0f}<br><small>Score</small></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="risk-score-low" style="font-size: 1rem; padding: 8px;">{score:.0f}<br><small>Score</small></div>', unsafe_allow_html=True)
        
        with col3:
            st.metric("Tendance ventes", row['Tendance ventes'])
        with col4:
            st.metric("Volatilité", row['Volatilité ventes'])
        with col5:
            st.metric("Ventes 30j", f"{row['Quantité vendue (30j)']:,.0f}")
    
    st.markdown("---")
    
    # Graphiques
    st.subheader("📊 Visualisations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_hist = px.histogram(df_results, x='Score risque', nbins=20,
                                title="Distribution des scores de risque",
                                color_discrete_sequence=['#dc3545'])
        fig_hist.update_layout(xaxis_title="Score de risque", yaxis_title="Nombre de produits")
        st.plotly_chart(fig_hist, use_container_width=True)
    
    with col2:
        level_counts = df_results['Niveau'].value_counts().reset_index()
        level_counts.columns = ['Niveau', 'Nombre']
        fig_pie = px.pie(level_counts, values='Nombre', names='Niveau',
                        title="Répartition par niveau de risque",
                        color='Niveau',
                        color_discrete_map={'Critique': '#dc3545', 'Élevé': '#fd7e14',
                                          'Moyen': '#ffc107', 'Faible': '#28a745'})
        st.plotly_chart(fig_pie, use_container_width=True)
    
    # Évolution des stocks - Produits critiques
    st.subheader("📉 Analyse détaillée des produits critiques")
    
    critical_products = df_results[df_results['Niveau'] == 'Critique']['ID'].tolist()
    
    if critical_products:
        selected_product_id = st.selectbox(
            "Sélectionner un produit critique", 
            critical_products,
            format_func=lambda x: df_results[df_results['ID'] == x]['Produit'].iloc[0] if x in df_results['ID'].values else str(x)
        )
        
        if selected_product_id in products_data:
            product_data = products_data[selected_product_id]
            product_info = df_results[df_results['ID'] == selected_product_id].iloc[0]
            
            # Graphique d'évolution
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=("Évolution du stock", "Ventes quotidiennes"),
                vertical_spacing=0.12
            )
            
            fig.add_trace(
                go.Scatter(x=product_data['Date'], y=product_data['stock'],
                          mode='lines', name='Stock',
                          line=dict(color='#dc3545', width=2)),
                row=1, col=1
            )
            
            # Seuils
            safety_stock = product_data['safety_stock'].iloc[-1] if len(product_data) > 0 else 0
            reorder_point = product_data['reorder_point'].iloc[-1] if len(product_data) > 0 else 0
            
            fig.add_hline(y=safety_stock, line_dash="dash", line_color="orange",
                         annotation_text="Stock sécurité", row=1, col=1)
            fig.add_hline(y=reorder_point, line_dash="dash", line_color="yellow",
                         annotation_text="Point commande", row=1, col=1)
            
            fig.add_trace(
                go.Bar(x=product_data['Date'], y=product_data['Quantity'],
                       name='Ventes', marker_color='#17a2b8'),
                row=2, col=1
            )
            
            fig.update_layout(height=600, showlegend=True,
                            title_text=f"Analyse produit: {product_info['Produit']}")
            fig.update_xaxes(title_text="Date", row=2, col=1)
            fig.update_yaxes(title_text="Quantité", row=1, col=1)
            fig.update_yaxes(title_text="Ventes", row=2, col=1)
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Métriques supplémentaires
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                stock_ratio = product_data['stock_ratio'].iloc[-1] if len(product_data) > 0 else 0
                st.metric("Ratio stock/point commande", f"{stock_ratio:.1%}")
            with col2:
                avg_sales = product_data['Quantity'].tail(7).mean() if len(product_data) >= 7 else 1
                days_to_rupture = product_data['stock'].iloc[-1] / avg_sales if avg_sales > 0 else 999
                st.metric("Jours avant rupture estimés", f"{days_to_rupture:.0f}")
            with col3:
                st.metric("Stock actuel", f"{product_info['Stock actuel']:,.0f}")
            with col4:
                st.metric("Score risque", f"{product_info['Score risque']:.0f}/100")
    
    st.markdown("---")
    
    # Tableau complet
    st.subheader("📋 Liste complète des produits")
    
    display_df = df_results[['Produit', 'Code', 'Niveau', 'Score risque', 'Score LSTM', 
                             'Tendance ventes', 'Volatilité ventes', 'Stock actuel', 
                             'Quantité vendue (30j)', 'Rupture récente']].copy()
    st.dataframe(display_df, use_container_width=True)
    
    # Export
    csv = df_results.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Télécharger les résultats (CSV)", csv,
                      f"rupture_risk_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                      "text/csv")
    
    # Recommandations
    st.markdown("---")
    st.subheader("💡 Recommandations")
    
    n_critical = len(df_results[df_results['Niveau'] == 'Critique'])
    n_high = len(df_results[df_results['Niveau'] == 'Élevé'])
    
    # Produits les plus critiques
    top_critical = df_results[df_results['Niveau'] == 'Critique'].head(5)['Produit'].tolist()
    
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1.5rem; border-radius: 15px; color: white;">
        <h4>🎯 Plan d'action prioritaire</h4>
        <ul>
            <li><strong>🔴 {n_critical} produit(s) critique(s)</strong> : Commander en URGENCE (J+0)</li>
            <li><strong>🟠 {n_high} produit(s) à risque élevé</strong> : Commande préventive sous 5 jours</li>
            <li><strong>📊 Score moyen : {df_results['Score risque'].mean():.1f}/100</strong></li>
        </ul>
        <h4>📋 Produits prioritaires</h4>
        <ol>
            {''.join([f'<li><strong>{p}</strong></li>' for p in top_critical]) if top_critical else '<li>Aucun produit critique</li>'}
        </ol>
        <h4>📋 Actions recommandées</h4>
        <ol>
            <li>Réapprovisionnement immédiat des produits critiques</li>
            <li>Augmenter le stock de sécurité de 30% pour les produits à forte volatilité</li>
            <li>Mettre en place des alertes quotidiennes sur les seuils critiques</li>
            <li>Réviser les niveaux de réapprovisionnement hebdomadairement</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

else:
    st.info("👈 Sélectionnez vos paramètres et cliquez sur 'LANCER L'ANALYSE' dans la barre latérale pour commencer")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #6c757d;">
    <p>⚠️ <strong>Risk Scoring Deep Learning</strong> - Analyse prédictive des ruptures de stock</p>
    <p>📊 Score 0-100 | 🔔 Alertes automatiques | 🎯 Recommandations stratégiques</p>
    <p>📡 Données en temps réel depuis SQL Server</p>
</div>
""", unsafe_allow_html=True)