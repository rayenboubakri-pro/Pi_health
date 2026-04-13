# stock_rupture_risk_scoring.py
# Deep Learning pour identifier les produits à risque de rupture
# Version autonome - Données générées en interne

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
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
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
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
# GÉNÉRATION DE DONNÉES INTERNES
# ============================================================================
def generate_product_data(num_products=50, days=180):
    """Génère des données de stock simulées pour les produits"""
    
    products = []
    product_names = [
        "Laptop Pro X1", "Smartphone Alpha", "Tablette Lite", "Écran 24p", "Souris Sans Fil",
        "Clavier Méca", "Casque Audio BT", "Webcam HD", "Disque SSD 1To", "RAM 16Go",
        "Carte Graphique", "Alimentation 650W", "Boîtier PC", "Ventilateur RGB", "Câble USB-C",
        "Hub USB 3.0", "Adaptateur HDMI", "Station Accueil", "Micro Casque", "Enceinte Bluetooth",
        "Routeur WiFi6", "Switch Réseau", "Carte Réseau", "Antenne WiFi", "Prise Connectée",
        "Lampe LED", "Caméra Sécurité", "Détecteur Mouvement", "Sirène Alarme", "Kit Domotique",
        "Imprimante Laser", "Scanner Document", "Papier A4", "Cartouche Encre", "Étiqueteuse",
        "Projecteur", "Télécommande", "Support Mural", "Sacoche Transport", "Chargeur Rapide"
    ]
    
    categories = ["Informatique", "Téléphonie", "Accessoires", "Réseau", "Domotique", "Bureau"]
    
    start_date = datetime.now() - timedelta(days=days)
    dates = [start_date + timedelta(days=i) for i in range(days)]
    
    for i in range(num_products):
        # Caractéristiques du produit
        product_name = product_names[i % len(product_names)] + f" {i+1}"
        category = categories[i % len(categories)]
        
        # Comportement de stock différent selon le risque
        risk_type = np.random.choice(["low", "medium", "high", "critical"], p=[0.3, 0.3, 0.25, 0.15])
        
        if risk_type == "low":
            base_stock = np.random.uniform(500, 1000)
            trend = np.random.uniform(-0.05, 0.05)
            volatility = np.random.uniform(0.05, 0.1)
            seasonality_amp = np.random.uniform(0, 0.1)
        elif risk_type == "medium":
            base_stock = np.random.uniform(200, 500)
            trend = np.random.uniform(-0.1, -0.02)
            volatility = np.random.uniform(0.1, 0.2)
            seasonality_amp = np.random.uniform(0.1, 0.2)
        elif risk_type == "high":
            base_stock = np.random.uniform(50, 200)
            trend = np.random.uniform(-0.2, -0.08)
            volatility = np.random.uniform(0.2, 0.35)
            seasonality_amp = np.random.uniform(0.15, 0.3)
        else:  # critical
            base_stock = np.random.uniform(10, 50)
            trend = np.random.uniform(-0.35, -0.15)
            volatility = np.random.uniform(0.3, 0.5)
            seasonality_amp = np.random.uniform(0.2, 0.4)
        
        # Générer la série temporelle
        stock_series = []
        purchases_series = []
        
        for j, date in enumerate(dates):
            # Composante tendance
            t = j / days
            trend_component = base_stock * (1 + trend * t)
            
            # Composante saisonnière (hebdomadaire)
            seasonal = seasonality_amp * base_stock * np.sin(2 * np.pi * (j % 7) / 7)
            
            # Bruit aléatoire
            noise = np.random.normal(0, volatility * base_stock)
            
            stock = max(0, trend_component + seasonal + noise)
            stock_series.append(stock)
            
            # Achats quotidiens (proportionnels à la demande)
            purchases = max(0, np.random.normal(base_stock / 30, base_stock / 60))
            purchases_series.append(purchases)
        
        # Ajouter quelques ruptures pour les produits à risque
        if risk_type in ["high", "critical"]:
            rupture_points = np.random.choice(range(days-30, days), size=np.random.randint(1, 4), replace=False)
            for rp in rupture_points:
                stock_series[rp:rp+5] = [max(0, stock_series[rp] * 0.1)] * 5
        
        products.append({
            'product_id': i + 1,
            'product_name': product_name,
            'category': category,
            'risk_type': risk_type,
            'stock_series': stock_series,
            'purchases_series': purchases_series,
            'dates': dates
        })
    
    return products

# ============================================================================
# MODÈLE LSTM POUR SCORING DE RISQUE
# ============================================================================
class RiskScoringLSTM(nn.Module):
    """LSTM pour prédire le score de risque de rupture"""
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2):
        super(RiskScoringLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.dropout(self.relu(self.fc1(lstm_out[:, -1, :])))
        out = self.dropout(self.relu(self.fc2(out)))
        out = torch.sigmoid(self.fc3(out))
        return out

# ============================================================================
# FONCTIONS D'EXTRACTION DE FEATURES
# ============================================================================
def extract_product_features(stock_series):
    """Extrait les features clés d'un produit pour la prédiction de risque"""
    if len(stock_series) < 30:
        return None
    
    stock_array = np.array(stock_series)
    
    features = {}
    
    # Statistiques de stock
    features['stock_mean'] = np.mean(stock_array)
    features['stock_std'] = np.std(stock_array)
    features['stock_min'] = np.min(stock_array)
    features['stock_max'] = np.max(stock_array)
    features['stock_trend'] = (stock_array[-1] - stock_array[0]) / (stock_array[0] + 1)
    
    # Tendance (dernières semaines)
    last_week = np.mean(stock_array[-7:])
    prev_week = np.mean(stock_array[-14:-7])
    features['weekly_change'] = (last_week - prev_week) / (prev_week + 1)
    
    # Volatilité
    returns = np.diff(stock_array) / (stock_array[:-1] + 1)
    features['volatility'] = np.std(returns)
    
    # Périodes de tension
    features['low_stock_ratio'] = np.mean(stock_array < np.mean(stock_array) * 0.3)
    
    # Coefficient de variation
    features['cv'] = features['stock_std'] / (features['stock_mean'] + 1)
    
    # Taux d'épuisement
    features['depletion_rate'] = -np.mean(np.diff(stock_array)) / (features['stock_mean'] + 1)
    
    # Nombre de jours sous seuil critique
    threshold = np.mean(stock_array) * 0.2
    features['days_below_threshold'] = np.sum(stock_array < threshold)
    
    return features

def compute_rupture_risk_score(stock_series):
    """Calcule un score de risque de rupture (0-100)"""
    if len(stock_series) < 30:
        return 0
    
    stock_array = np.array(stock_series)
    scores = []
    
    # 1. Niveau de stock actuel (30 points)
    current_stock = stock_array[-1]
    avg_stock = np.mean(stock_array)
    stock_ratio = min(1, current_stock / (avg_stock + 1))
    stock_score = (1 - stock_ratio) * 30
    scores.append(stock_score)
    
    # 2. Tendance (25 points)
    last_week = np.mean(stock_array[-7:])
    prev_week = np.mean(stock_array[-14:-7])
    if prev_week > 0:
        trend = max(0, (prev_week - last_week) / prev_week)
    else:
        trend = 0
    trend_score = min(25, trend * 100)
    scores.append(trend_score)
    
    # 3. Volatilité (15 points)
    returns = np.diff(stock_array) / (stock_array[:-1] + 1)
    volatility = np.std(returns)
    volatility_score = min(15, volatility * 50)
    scores.append(volatility_score)
    
    # 4. Historique de rupture (20 points)
    threshold = avg_stock * 0.2
    rupture_history = np.mean(stock_array < threshold)
    history_score = rupture_history * 20
    scores.append(history_score)
    
    # 5. Vitesse d'épuisement (10 points)
    depletion = -np.mean(np.diff(stock_array)) / (avg_stock + 1)
    depletion_score = min(10, max(0, depletion * 100))
    scores.append(depletion_score)
    
    return sum(scores)

# ============================================================================
# CHARGEMENT ET ANALYSE DES DONNÉES
# ============================================================================

st.markdown("### 📅 Configuration de l'analyse")

col1, col2 = st.columns(2)
with col1:
    num_products = st.slider("Nombre de produits à analyser", 20, 100, 50)
with col2:
    analysis_days = st.slider("Période d'analyse (jours)", 90, 365, 180)

if st.button("🚀 LANCER L'ANALYSE DE TOUS LES PRODUITS", type="primary", use_container_width=True):
    with st.spinner(f"Génération et analyse des données pour {num_products} produits..."):
        
        # Générer les données
        products = generate_product_data(num_products, analysis_days)
        
        st.session_state['products'] = products
        st.success(f"✅ {len(products)} produits générés avec succès!")

# ============================================================================
# ANALYSE DES RISQUES
# ============================================================================
if 'products' in st.session_state:
    st.markdown("---")
    st.markdown("## 🔍 Analyse des risques de rupture par produit")
    
    # Paramètres
    col1, col2, col3 = st.columns(3)
    with col1:
        min_days = st.slider("Nombre minimum de jours d'historique", 30, 90, 30)
    with col2:
        risk_threshold = st.slider("Seuil de risque critique (%)", 50, 90, 70)
    with col3:
        show_top_n = st.selectbox("Afficher Top N produits", [10, 20, 30, 50])
    
    if st.button("🎯 IDENTIFIER LES PRODUITS À RISQUE", type="primary", use_container_width=True):
        products = st.session_state['products']
        
        all_products_risk = []
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for idx, product in enumerate(products):
            status_text.text(f"Analyse produit {idx+1}/{len(products)}: {product['product_name']}...")
            
            stock_series = product['stock_series']
            
            if len(stock_series) < min_days:
                continue
            
            # Extraire features
            features = extract_product_features(stock_series)
            
            if features:
                # Calculer score de risque
                risk_score = compute_rupture_risk_score(stock_series)
                
                # Déterminer si rupture réelle dans l'historique
                avg_stock = np.mean(stock_series)
                threshold = avg_stock * 0.2
                actual_rupture = np.any(np.array(stock_series) < threshold)
                
                all_products_risk.append({
                    'product_id': product['product_id'],
                    'product_name': product['product_name'],
                    'category': product['category'],
                    'risk_score': risk_score,
                    'risk_level': 'Critique' if risk_score > risk_threshold else 'Élevé' if risk_score > 50 else 'Moyen' if risk_score > 30 else 'Faible',
                    'stock_mean': features['stock_mean'],
                    'stock_trend': features['stock_trend'],
                    'volatility': features['volatility'],
                    'depletion_rate': features['depletion_rate'],
                    'actual_rupture': actual_rupture,
                    'simulated_risk': product['risk_type']
                })
            
            progress_bar.progress((idx + 1) / len(products))
        
        progress_bar.empty()
        status_text.empty()
        
        if all_products_risk:
            risk_df = pd.DataFrame(all_products_risk)
            risk_df = risk_df.sort_values('risk_score', ascending=False)
            
            st.session_state['risk_df'] = risk_df
            
            # =================================================================
            # DASHBOARD DES RISQUES
            # =================================================================
            
            # Statistiques globales
            st.markdown("## 📊 Synthèse des risques")
            
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.metric("📦 Produits analysés", len(risk_df))
            with col2:
                n_critical = len(risk_df[risk_df['risk_level'] == 'Critique'])
                st.metric("🔴 Produits critiques", n_critical, delta=f"{n_critical/len(risk_df)*100:.0f}%")
            with col3:
                n_high = len(risk_df[risk_df['risk_level'] == 'Élevé'])
                st.metric("🟠 Risque élevé", n_high)
            with col4:
                n_medium = len(risk_df[risk_df['risk_level'] == 'Moyen'])
                st.metric("🟡 Risque moyen", n_medium)
            with col5:
                st.metric("📊 Score moyen", f"{risk_df['risk_score'].mean():.1f}/100")
            
            # Top produits à risque
            st.markdown(f"## 🚨 TOP {show_top_n} - Produits les plus à risque de rupture")
            
            top_risk = risk_df.head(show_top_n)
            
            for idx, row in top_risk.iterrows():
                risk_class = "risk-score-critical" if row['risk_level'] == 'Critique' else "risk-score-high" if row['risk_level'] == 'Élevé' else "risk-score-medium" if row['risk_level'] == 'Moyen' else "risk-score-low"
                
                col1, col2, col3, col4, col5 = st.columns([3, 1, 1, 1, 1])
                with col1:
                    st.markdown(f"""
                    <div class="product-card">
                        <strong>{row['product_name']}</strong><br>
                        <small>ID: {row['product_id']} | {row['category']}</small>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown(f'<div class="{risk_class}" style="font-size: 1rem; padding: 10px;">{row["risk_score"]:.0f}<br><small>Score</small></div>', unsafe_allow_html=True)
                with col3:
                    trend_color = "🟢" if row['stock_trend'] > 0 else "🔴"
                    st.metric("Tendance", f"{trend_color} {abs(row['stock_trend']):.1%}")
                with col4:
                    st.metric("Volatilité", f"{row['volatility']:.2%}")
                with col5:
                    st.metric("Historique", "⚠️ Rupture" if row['actual_rupture'] else "✅ OK")
            
            # Graphique des risques
            st.markdown("## 📈 Distribution des scores de risque")
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig_hist = px.histogram(risk_df, x='risk_score', nbins=20, 
                                         title="Distribution des scores de risque",
                                         color_discrete_sequence=['#dc3545'])
                fig_hist.update_layout(xaxis_title="Score de risque", yaxis_title="Nombre de produits")
                st.plotly_chart(fig_hist, use_container_width=True)
            
            with col2:
                fig_box = px.box(risk_df, y='risk_score', title="Boxplot des scores de risque",
                                color_discrete_sequence=['#fd7e14'])
                st.plotly_chart(fig_box, use_container_width=True)
            
            # Heatmap des caractéristiques
            st.markdown("## 🔥 Matrice de corrélation des risques")
            
            corr_cols = ['risk_score', 'stock_trend', 'volatility', 'depletion_rate']
            corr_matrix = risk_df[corr_cols].corr()
            
            fig_corr = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                                 title="Corrélation entre indicateurs de risque",
                                 color_continuous_scale='RdBu_r')
            st.plotly_chart(fig_corr, use_container_width=True)
            
            # Analyse par niveau de risque
            st.markdown("## 📊 Analyse par niveau de risque")
            
            risk_levels = risk_df.groupby('risk_level').agg({
                'product_id': 'count',
                'risk_score': 'mean',
                'volatility': 'mean'
            }).reset_index()
            risk_levels.columns = ['Niveau', 'Nombre', 'Score moyen', 'Volatilité moyenne']
            
            col1, col2 = st.columns(2)
            with col1:
                fig_pie = px.pie(risk_levels, values='Nombre', names='Niveau', 
                                 title="Répartition par niveau de risque",
                                 color='Niveau',
                                 color_discrete_map={'Critique': '#dc3545', 'Élevé': '#fd7e14', 
                                                    'Moyen': '#ffc107', 'Faible': '#28a745'})
                st.plotly_chart(fig_pie, use_container_width=True)
            
            with col2:
                fig_bar = px.bar(risk_levels, x='Niveau', y='Score moyen',
                                 title="Score moyen par niveau",
                                 color='Niveau',
                                 color_discrete_map={'Critique': '#dc3545', 'Élevé': '#fd7e14', 
                                                    'Moyen': '#ffc107', 'Faible': '#28a745'})
                st.plotly_chart(fig_bar, use_container_width=True)
            
            # Analyse par catégorie
            st.markdown("## 🏷️ Analyse par catégorie de produit")
            
            category_analysis = risk_df.groupby('category').agg({
                'product_id': 'count',
                'risk_score': 'mean',
                'volatility': 'mean'
            }).reset_index()
            category_analysis.columns = ['Catégorie', 'Nb produits', 'Score moyen', 'Volatilité moyenne']
            category_analysis = category_analysis.sort_values('Score moyen', ascending=False)
            
            fig_cat = px.bar(category_analysis, x='Catégorie', y='Score moyen',
                            title="Score de risque moyen par catégorie",
                            color='Score moyen', color_continuous_scale='Reds')
            st.plotly_chart(fig_cat, use_container_width=True)
            
            # Visualisation des séries temporelles des produits critiques
            st.markdown("## 📉 Évolution du stock - Produits critiques")
            
            critical_products = risk_df[risk_df['risk_level'] == 'Critique'].head(5)
            
            if not critical_products.empty:
                fig = make_subplots(rows=len(critical_products), cols=1, 
                                   subplot_titles=critical_products['product_name'].tolist())
                
                for i, (idx, row) in enumerate(critical_products.iterrows()):
                    product = next(p for p in products if p['product_id'] == row['product_id'])
                    dates = product['dates']
                    stock = product['stock_series']
                    
                    fig.add_trace(
                        go.Scatter(x=dates, y=stock, mode='lines', name=row['product_name'],
                                  line=dict(color='#dc3545', width=2)),
                        row=i+1, col=1
                    )
                    
                    # Ajouter seuil critique
                    threshold = np.mean(stock) * 0.2
                    fig.add_hline(y=threshold, line_dash="dash", line_color="orange",
                                 row=i+1, col=1)
                
                fig.update_layout(height=400*len(critical_products), showlegend=False,
                                 title_text="Évolution des stocks - Produits critiques")
                fig.update_xaxes(title_text="Date")
                fig.update_yaxes(title_text="Stock")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Aucun produit critique détecté")
            
            # Détail de tous les produits
            st.markdown("## 📋 Liste complète des produits analysés")
            
            display_df = risk_df.copy()
            display_df['risk_score'] = display_df['risk_score'].apply(lambda x: f"{x:.1f}/100")
            display_df['stock_trend'] = display_df['stock_trend'].apply(lambda x: f"{x:+.1%}")
            display_df['volatility'] = display_df['volatility'].apply(lambda x: f"{x:.2%}")
            display_df['depletion_rate'] = display_df['depletion_rate'].apply(lambda x: f"{x:.2%}")
            
            st.dataframe(display_df[['product_name', 'category', 'risk_level', 'risk_score', 
                                    'stock_trend', 'volatility', 'depletion_rate', 'actual_rupture']], 
                        use_container_width=True)
            
            # Export
            st.markdown("## 📤 Export des résultats")
            csv = risk_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Télécharger l'analyse des risques (CSV)",
                data=csv,
                file_name=f"rupture_risk_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
            
            # Recommandations
            st.markdown("## 💡 Recommandations stratégiques")
            
            critical_products = risk_df[risk_df['risk_level'] == 'Critique']
            high_risk_products = risk_df[risk_df['risk_level'] == 'Élevé']
            
            st.markdown(f"""
            <div style="background-color: #f8f9fa; padding: 1.5rem; border-radius: 10px;">
                <h4>🎯 Actions prioritaires</h4>
                <ul>
                    <li><strong>🔴 {len(critical_products)} produits critiques</strong> : Action immédiate requise - Commander en urgence</li>
                    <li><strong>🟠 {len(high_risk_products)} produits à risque élevé</strong> : Surveillance renforcée - Commande préventive</li>
                    <li><strong>📊 Score de risque moyen : {risk_df['risk_score'].mean():.1f}/100</strong></li>
                </ul>
                <h4>📋 Plan d'action recommandé</h4>
                <ol>
                    <li><strong>Pour les produits critiques ({len(critical_products)} produits)</strong> : 
                        <ul>
                            <li>Commande d'urgence dans les 24h</li>
                            <li>Contacter les fournisseurs prioritaires</li>
                            <li>Activer les stocks de sécurité</li>
                        </ul>
                    </li>
                    <li><strong>Pour les produits à risque élevé ({len(high_risk_products)} produits)</strong> : 
                        <ul>
                            <li>Commande préventive dans les 5 jours</li>
                            <li>Augmenter le stock de sécurité de 30%</li>
                            <li>Mettre en place une alerte quotidienne</li>
                        </ul>
                    </li>
                    <li><strong>Pour les produits volatils</strong> : 
                        <ul>
                            <li>Réviser les niveaux de réapprovisionnement</li>
                            <li>Mettre en place un suivi hebdomadaire</li>
                        </ul>
                    </li>
                </ol>
                <h4>📈 Indicateurs clés à surveiller</h4>
                <ul>
                    <li>Tendance d'épuisement : {risk_df['depletion_rate'].mean():.2%} en moyenne</li>
                    <li>Volatilité moyenne : {risk_df['volatility'].mean():.2%}</li>
                    <li>Produits avec historique de rupture : {risk_df['actual_rupture'].sum()}</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("Aucun produit ne répond aux critères d'analyse")

# ============================================================================
# PRÉDICTION AVEC DEEP LEARNING
# ============================================================================
if 'products' in st.session_state:
    st.markdown("---")
    st.markdown("## 🤖 Prédiction Deep Learning - Rupture dans les 7 jours")
    
    col1, col2 = st.columns(2)
    with col1:
        lstm_epochs = st.slider("Nombre d'epochs d'entraînement", 20, 100, 50)
    with col2:
        lstm_hidden_size = st.selectbox("Taille du réseau LSTM", [32, 64, 128, 256], index=2)
    
    if st.button("🧠 LANCER LA PRÉDICTION AVEC LSTM", type="primary", use_container_width=True):
        with st.spinner("Entraînement du modèle Deep Learning en cours..."):
            products = st.session_state['products']
            
            # Préparer les séquences pour tous les produits
            all_sequences = []
            all_labels = []
            product_ids = []
            
            seq_length = 30
            scaler = MinMaxScaler()
            
            for product in products:
                stock_series = np.array(product['stock_series']).reshape(-1, 1)
                
                if len(stock_series) < 60:
                    continue
                
                # Normaliser
                scaled_stock = scaler.fit_transform(stock_series)
                
                # Créer séquences
                for i in range(seq_length, len(scaled_stock) - 7):
                    sequence = scaled_stock[i-seq_length:i]
                    future_stock = scaled_stock[i+7:i+8]
                    
                    # Label: rupture si stock futur < 20% de la moyenne historique
                    historical_mean = np.mean(scaled_stock[:i])
                    label = 1 if future_stock[0][0] < historical_mean * 0.3 else 0
                    
                    all_sequences.append(sequence)
                    all_labels.append(label)
                    product_ids.append(product['product_id'])
            
            if len(all_sequences) > 100:
                X = np.array(all_sequences)
                y = np.array(all_labels)
                
                # Split
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                
                # Convertir en tenseurs PyTorch
                X_train_tensor = torch.FloatTensor(X_train)
                y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
                X_test_tensor = torch.FloatTensor(X_test)
                y_test_tensor = torch.FloatTensor(y_test).reshape(-1, 1)
                
                # Créer le modèle
                model = RiskScoringLSTM(input_size=1, hidden_size=lstm_hidden_size, num_layers=2)
                criterion = nn.BCELoss()
                optimizer = optim.Adam(model.parameters(), lr=0.001)
                
                # Entraînement avec barre de progression
                train_progress = st.progress(0)
                loss_placeholder = st.empty()
                
                model.train()
                for epoch in range(lstm_epochs):
                    optimizer.zero_grad()
                    output = model(X_train_tensor)
                    loss = criterion(output, y_train_tensor)
                    loss.backward()
                    optimizer.step()
                    
                    train_progress.progress((epoch + 1) / lstm_epochs)
                    if (epoch + 1) % 10 == 0:
                        loss_placeholder.info(f"Epoch {epoch+1}/{lstm_epochs} - Loss: {loss.item():.4f}")
                
                train_progress.empty()
                loss_placeholder.empty()
                
                # Évaluation
                model.eval()
                with torch.no_grad():
                    predictions = model(X_test_tensor).numpy()
                    pred_classes = (predictions > 0.5).astype(int)
                    
                    accuracy = accuracy_score(y_test, pred_classes)
                    precision = precision_score(y_test, pred_classes, zero_division=0)
                    recall = recall_score(y_test, pred_classes, zero_division=0)
                    f1 = f1_score(y_test, pred_classes, zero_division=0)
                
                st.success(f"✅ Modèle entraîné avec succès!")
                
                # Métriques du modèle
                st.markdown("### 📊 Performance du modèle")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Accuracy", f"{accuracy:.2%}")
                with col2:
                    st.metric("Precision", f"{precision:.2%}")
                with col3:
                    st.metric("Recall", f"{recall:.2%}")
                with col4:
                    st.metric("F1-Score", f"{f1:.2%}")
                
                # Prédictions sur les produits
                st.markdown("### 🎯 Prédictions de rupture par produit")
                
                product_predictions = []
                
                for product in products[:30]:  # Limite à 30 produits pour performance
                    stock_series = np.array(product['stock_series']).reshape(-1, 1)
                    
                    if len(stock_series) >= seq_length:
                        # Normaliser avec le même scaler
                        scaled_stock = scaler.fit_transform(stock_series)
                        
                        # Dernière séquence
                        last_sequence = scaled_stock[-seq_length:]
                        input_tensor = torch.FloatTensor(last_sequence).unsqueeze(0)
                        
                        with torch.no_grad():
                            risk_prob = model(input_tensor).numpy()[0][0]
                        
                        # Score de risque (0-100)
                        risk_score = risk_prob * 100
                        
                        product_predictions.append({
                            'Produit': product['product_name'],
                            'Catégorie': product['category'],
                            'Risque rupture (7j)': f"{risk_prob:.1%}",
                            'Score risque': f"{risk_score:.0f}/100",
                            'Niveau': '🔴 Critique' if risk_prob > 0.7 else '🟠 Élevé' if risk_prob > 0.5 else '🟡 Moyen' if risk_prob > 0.3 else '🟢 Faible',
                            'Action recommandée': 'Commande urgente' if risk_prob > 0.7 else 'Surveillance renforcée' if risk_prob > 0.5 else 'Suivi normal' if risk_prob > 0.3 else 'Stock OK'
                        })
                
                pred_df = pd.DataFrame(product_predictions)
                pred_df = pred_df.sort_values('Risque rupture (7j)', ascending=False)
                st.dataframe(pred_df, use_container_width=True)
                
                # Graphique des prédictions
                st.markdown("### 📈 Distribution des probabilités de rupture")
                
                risk_probs = [float(p['Risque rupture (7j)'].replace('%', '')) / 100 for p in product_predictions]
                
                fig_pred = px.histogram(x=risk_probs, nbins=20,
                                        title="Distribution des probabilités de rupture à 7 jours",
                                        labels={'x': 'Probabilité de rupture', 'y': 'Nombre de produits'},
                                        color_discrete_sequence=['#dc3545'])
                st.plotly_chart(fig_pred, use_container_width=True)
                
                # Recommandations basées sur le modèle
                critical_pred = [p for p in product_predictions if 'Critique' in p['Niveau']]
                high_pred = [p for p in product_predictions if 'Élevé' in p['Niveau']]
                
                st.markdown("### 💡 Alertes et recommandations")
                
                if critical_pred:
                    st.error(f"""
                    ⚠️ **ALERTE CRITIQUE** - {len(critical_pred)} produits risquent une rupture dans les 7 jours :
                    
                    {', '.join([p['Produit'] for p in critical_pred[:5]])}
                    
                    **Actions immédiates** : Commander d'urgence ces produits et contacter les fournisseurs.
                    """)
                
                if high_pred:
                    st.warning(f"""
                    🟠 **SURVEILLANCE RENFORCÉE** - {len(high_pred)} produits présentent un risque élevé :
                    
                    {', '.join([p['Produit'] for p in high_pred[:5]])}
                    
                    **Actions** : Planifier une commande préventive dans les 3-5 jours.
                    """)
                
            else:
                st.warning("Pas assez de données pour l'entraînement du modèle (minimum 100 séquences requises)")

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #6c757d;">
    <p>⚠️ <strong>Risk Scoring Deep Learning</strong> - Identification des produits à risque de rupture</p>
    <p>📊 Analyse basée sur LSTM | 🎯 Score 0-100 | 🔔 Alertes automatiques</p>
    <p>💡 Version autonome - Données générées en interne</p>
</div>
""", unsafe_allow_html=True)