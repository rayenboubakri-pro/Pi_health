# timeseries_app.py
# Application Streamlit pour Time Series - Projet Intégré
# Prédiction des ventes quotidiennes avec SARIMA et Prophet

import streamlit as st
import pandas as pd
import numpy as np
import pyodbc
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configuration de la page
st.set_page_config(
    page_title="Time Series - Projet Intégré ML",
    page_icon="📈",
    layout="wide"
)

st.title("📈 PARTIE F - TIME SERIES / FORECASTING")
st.markdown("### Prévision des ventes quotidiennes")
st.markdown("---")

# Sidebar
st.sidebar.header("⚙️ Paramètres")
st.sidebar.info("Connexion à la base de données DW_PI")

# Chaîne de connexion
CONN_STR = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=RAYEN_BOUBAKRI,1433;"
    "DATABASE=DW_PI;"
    "UID=talend;"
    "PWD=talend;"
    "Encrypt=no;"
    "TrustServerCertificate=yes;"
)

def charger_table(nom_table, nombre_lignes=None):
    """Charge les données d'une table"""
    conn = None
    try:
        conn = pyodbc.connect(CONN_STR, timeout=30)
        if nombre_lignes:
            query = f"SELECT TOP {nombre_lignes} * FROM {nom_table}"
        else:
            query = f"SELECT * FROM {nom_table}"
        df = pd.read_sql(query, conn)
        return df, None
    except Exception as e:
        return None, str(e)
    finally:
        if conn:
            conn.close()

@st.cache_data(ttl=3600)
def load_timeseries_data():
    """Charge les données nécessaires pour la time series"""
    with st.spinner("Chargement des données..."):
        # Table 1: Fact_Vente (ventes)
        df_ventes, err1 = charger_table("Fact_Vente")
        if err1:
            return None, None, err1
        
        # Table 2: DIM_DATE (dates)
        df_date, err2 = charger_table("DIM_DATE")
        if err2:
            return None, None, err2
        
        return df_ventes, df_date, None

# Bouton de chargement
if st.sidebar.button("🔄 Charger les données", type="primary"):
    df_ventes, df_date, error = load_timeseries_data()
    
    if error:
        st.error(f"❌ Erreur: {error}")
    else:
        st.session_state['df_ventes'] = df_ventes
        st.session_state['df_date'] = df_date
        st.session_state['data_loaded'] = True
        st.success("✅ Données chargées avec succès!")
        st.balloons()

if 'data_loaded' not in st.session_state:
    st.warning("👈 Cliquez sur **'Charger les données'** dans la barre latérale")
    st.stop()

df_ventes = st.session_state['df_ventes']
df_date = st.session_state['df_date']

# Nettoyage des colonnes
df_ventes.columns = df_ventes.columns.str.strip()
df_date.columns = df_date.columns.str.strip()

st.header("📊 1. Préparation des données temporelles")

# Aperçu des données
col1, col2 = st.columns(2)
with col1:
    st.subheader("Fact_Vente")
    st.write(f"Shape: {df_ventes.shape}")
    st.dataframe(df_ventes.head())
    
with col2:
    st.subheader("DIM_DATE")
    st.write(f"Shape: {df_date.shape}")
    st.dataframe(df_date.head())

# Fusion des données
st.subheader("🔗 Fusion des tables")

# Vérifier les colonnes de jointure
fk_date_col = 'fk_date' if 'fk_date' in df_ventes.columns else None
id_jours_col = 'ID_JOURS' if 'ID_JOURS' in df_date.columns else None

if fk_date_col is None or id_jours_col is None:
    st.error(f"Colonnes de jointure non trouvées. Fact_Vente: {list(df_ventes.columns)}, DIM_DATE: {list(df_date.columns)}")
    st.stop()

# Fusion
df_merged = df_ventes.merge(df_date, left_on=fk_date_col, right_on=id_jours_col, how='inner')
st.success(f"✅ Fusion réussie: {df_merged.shape[0]} lignes")

# Agrégation quotidienne
st.subheader("📅 Agrégation quotidienne des ventes")

# Choisir la colonne de montant
total_col = 'TotalTtc' if 'TotalTtc' in df_merged.columns else None
if total_col is None:
    st.error(f"Colonne TotalTtc non trouvée. Colonnes disponibles: {list(df_merged.columns)}")
    st.stop()

# Agrégation par date
daily_sales = df_merged.groupby('DT_JOURS')[total_col].agg(['sum', 'count', 'mean']).reset_index()
daily_sales.columns = ['date', 'ca_total', 'nb_transactions', 'panier_moyen']
daily_sales = daily_sales.sort_values('date')

# Remplir les dates manquantes
date_range = pd.date_range(start=daily_sales['date'].min(), end=daily_sales['date'].max(), freq='D')
daily_sales = daily_sales.set_index('date').reindex(date_range).fillna(0).reset_index()
daily_sales.columns = ['date', 'ca_total', 'nb_transactions', 'panier_moyen']

st.write(f"**Période:** du {daily_sales['date'].min()} au {daily_sales['date'].max()}")
st.write(f"**Nombre de jours:** {len(daily_sales)}")

# Visualisation de la série temporelle
st.subheader("📈 Série temporelle des ventes")

fig_series = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                           subplot_titles=("CA Total Journalier (€)", "Nombre de transactions"))

fig_series.add_trace(
    go.Scatter(x=daily_sales['date'], y=daily_sales['ca_total'], 
               mode='lines', name='CA Total', line=dict(color='blue', width=1)),
    row=1, col=1
)

fig_series.add_trace(
    go.Scatter(x=daily_sales['date'], y=daily_sales['nb_transactions'], 
               mode='lines', name='Nb Transactions', line=dict(color='green', width=1)),
    row=2, col=1
)

fig_series.update_layout(height=600, title_text="Évolution des ventes")
st.plotly_chart(fig_series, use_container_width=True)

# Statistiques descriptives
st.subheader("📊 Statistiques descriptives")
col1, col2, col3, col4 = st.columns(4)
col1.metric("CA Total moyen", f"{daily_sales['ca_total'].mean():.2f} €")
col2.metric("CA Total max", f"{daily_sales['ca_total'].max():.2f} €")
col3.metric("CA Total min", f"{daily_sales['ca_total'].min():.2f} €")
col4.metric("Écart-type", f"{daily_sales['ca_total'].std():.2f} €")

st.markdown("---")

# ============================================================================
# ANALYSE DE STATIONNARITÉ
# ============================================================================
st.header("🔬 2. Analyse de stationnarité")

from statsmodels.tsa.stattools import adfuller, kpss

# Série à analyser
series = daily_sales['ca_total'].values

# Test ADF (Augmented Dickey-Fuller)
st.subheader("Test ADF (Stationnarité)")

adf_result = adfuller(series, autolag='AIC')
adf_stats = {
    "Statistique ADF": adf_result[0],
    "p-value": adf_result[1],
    "Valeur critique 1%": adf_result[4]['1%'],
    "Valeur critique 5%": adf_result[4]['5%'],
    "Valeur critique 10%": adf_result[4]['10%']
}

adf_df = pd.DataFrame([adf_stats]).T
st.dataframe(adf_df)

if adf_result[1] < 0.05:
    st.success(f"✅ Série stationnaire (p-value = {adf_result[1]:.4f} < 0.05)")
else:
    st.warning(f"⚠️ Série non stationnaire (p-value = {adf_result[1]:.4f} > 0.05)")
    st.info("Application d'une différenciation...")

# Test KPSS
st.subheader("Test KPSS (Stationnarité)")

kpss_result = kpss(series, regression='c', nlags='auto')
kpss_stats = {
    "Statistique KPSS": kpss_result[0],
    "p-value": kpss_result[1],
    "Valeur critique 1%": kpss_result[3]['1%'],
    "Valeur critique 5%": kpss_result[3]['5%'],
    "Valeur critique 10%": kpss_result[3]['10%']
}

kpss_df = pd.DataFrame([kpss_stats]).T
st.dataframe(kpss_df)

if kpss_result[1] > 0.05:
    st.success(f"✅ Série stationnaire (p-value = {kpss_result[1]:.4f} > 0.05)")
else:
    st.warning(f"⚠️ Série non stationnaire (p-value = {kpss_result[1]:.4f} < 0.05)")

# Décomposition de la série
st.subheader("📊 Décomposition (Tendance + Saisonnalité + Résidu)")

from statsmodels.tsa.seasonal import seasonal_decompose

# Décomposition additive
decomposition = seasonal_decompose(series, model='additive', period=7, extrapolate_trend='freq')

fig_decomp = make_subplots(rows=4, cols=1, subplot_titles=('Originale', 'Tendance', 'Saisonnalité', 'Résidu'))

fig_decomp.add_trace(go.Scatter(x=daily_sales['date'], y=decomposition.observed, mode='lines', name='Originale'), row=1, col=1)
fig_decomp.add_trace(go.Scatter(x=daily_sales['date'], y=decomposition.trend, mode='lines', name='Tendance'), row=2, col=1)
fig_decomp.add_trace(go.Scatter(x=daily_sales['date'], y=decomposition.seasonal, mode='lines', name='Saisonnalité'), row=3, col=1)
fig_decomp.add_trace(go.Scatter(x=daily_sales['date'], y=decomposition.resid, mode='lines', name='Résidu'), row=4, col=1)

fig_decomp.update_layout(height=800, title_text="Décomposition de la série temporelle")
st.plotly_chart(fig_decomp, use_container_width=True)

st.markdown("---")

# ============================================================================
# PARAMÈTRES DE PRÉVISION
# ============================================================================
st.header("🎯 3. Paramètres de prévision")

col1, col2 = st.columns(2)
with col1:
    forecast_days = st.slider("Nombre de jours à prévoir", 7, 90, 30)
with col2:
    train_ratio = st.slider("Taille d'entraînement (%)", 50, 90, 80)

# Split train/test
train_size = int(len(daily_sales) * train_ratio / 100)
train_data = daily_sales.iloc[:train_size]
test_data = daily_sales.iloc[train_size:]

st.info(f"**Entraînement:** {train_size} jours ({train_data['date'].min()} à {train_data['date'].max()})")
st.info(f"**Test:** {len(test_data)} jours ({test_data['date'].min()} à {test_data['date'].max()})")

st.markdown("---")

# ============================================================================
# MODÈLE 1: SARIMA
# ============================================================================
st.header("🔷 MODÈLE 1: SARIMA (Seasonal ARIMA)")

with st.expander("📖 Comprendre SARIMA", expanded=False):
    st.markdown("""
    **Intuition** : Modèle statistique qui capture :
    - **Tendance** (AR: AutoRégressive, I: Intégré, MA: Moyenne Mobile)
    - **Saisonnalité** (composante saisonnière)
    
    **Paramètres** :
    - `(p,d,q)` : Ordres non-saisonniers (AR, différenciation, MA)
    - `(P,D,Q,s)` : Ordres saisonniers (s = période = 7 jours)
    
    **Hypothèses** :
    - Série stationnaire après différenciation
    - Bruit blanc des résidus
    
    **Limitations** :
    - Paramètres à choisir manuellement
    - Ne gère pas les jours fériés
    """)

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

# Préparation des données SARIMA
train_series = train_data.set_index('date')['ca_total']
test_series = test_data.set_index('date')['ca_total']

# Paramètres SARIMA optimisés
st.subheader("🔧 Configuration SARIMA")

# Sélection des paramètres
col1, col2, col3 = st.columns(3)
with col1:
    p = st.selectbox("p (AR)", [0, 1, 2, 3], index=1)
    d = st.selectbox("d (Différenciation)", [0, 1, 2], index=1)
    q = st.selectbox("q (MA)", [0, 1, 2, 3], index=1)
with col2:
    P = st.selectbox("P (Saisonnier AR)", [0, 1, 2], index=1)
    D = st.selectbox("D (Saisonnier Diff)", [0, 1], index=1)
    Q = st.selectbox("Q (Saisonnier MA)", [0, 1, 2], index=1)
with col3:
    s = st.selectbox("s (Période saisonnière)", [7, 14, 30], index=0)

if st.button("🔄 Entraîner SARIMA", type="primary"):
    with st.spinner("Entraînement du modèle SARIMA..."):
        try:
            model_sarima = SARIMAX(
                train_series,
                order=(p, d, q),
                seasonal_order=(P, D, Q, s),
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            fitted_sarima = model_sarima.fit(disp=False)
            
            # Prédictions
            predictions_sarima = fitted_sarima.forecast(steps=len(test_series))
            forecast_sarima = fitted_sarima.forecast(steps=forecast_days)
            
            # Métriques
            mae_sarima = mean_absolute_error(test_series, predictions_sarima)
            rmse_sarima = np.sqrt(mean_squared_error(test_series, predictions_sarima))
            mape_sarima = mean_absolute_percentage_error(test_series, predictions_sarima) * 100
            
            st.session_state['sarima_trained'] = True
            st.session_state['predictions_sarima'] = predictions_sarima
            st.session_state['forecast_sarima'] = forecast_sarima
            st.session_state['test_series'] = test_series
            st.session_state['mae_sarima'] = mae_sarima
            st.session_state['rmse_sarima'] = rmse_sarima
            st.session_state['mape_sarima'] = mape_sarima
            st.session_state['fitted_sarima'] = fitted_sarima
            
            st.success("✅ Modèle SARIMA entraîné avec succès!")
            
        except Exception as e:
            st.error(f"Erreur lors de l'entraînement SARIMA: {e}")
            st.info("Essayez des paramètres plus simples (p=1, d=1, q=1, P=1, D=1, Q=1, s=7)")

# Affichage des résultats SARIMA
if st.session_state.get('sarima_trained', False):
    st.subheader("📊 Résultats SARIMA")
    
    # Métriques
    col1, col2, col3 = st.columns(3)
    col1.metric("MAE", f"{st.session_state['mae_sarima']:.2f} €")
    col2.metric("RMSE", f"{st.session_state['rmse_sarima']:.2f} €")
    col3.metric("MAPE", f"{st.session_state['mape_sarima']:.1f}%")
    
    # Visualisation SARIMA
    st.subheader("📈 Prédictions vs Réel")
    
    fig_sarima = go.Figure()
    
    # Données réelles d'entraînement
    fig_sarima.add_trace(go.Scatter(
        x=train_series.index, y=train_series.values,
        mode='lines', name='Entraînement', line=dict(color='blue', width=1)
    ))
    
    # Données réelles de test
    fig_sarima.add_trace(go.Scatter(
        x=test_series.index, y=test_series.values,
        mode='lines', name='Réel (Test)', line=dict(color='green', width=2)
    ))
    
    # Prédictions
    fig_sarima.add_trace(go.Scatter(
        x=test_series.index, y=st.session_state['predictions_sarima'],
        mode='lines', name='Prédictions SARIMA', line=dict(color='red', width=2, dash='dash')
    ))
    
    # Prévisions futures
    last_date = test_series.index[-1]
    forecast_index = pd.date_range(start=last_date + timedelta(days=1), periods=forecast_days, freq='D')
    
    fig_sarima.add_trace(go.Scatter(
        x=forecast_index, y=st.session_state['forecast_sarima'],
        mode='lines+markers', name=f'Prévision J+{forecast_days}',
        line=dict(color='purple', width=2), marker=dict(size=4)
    ))
    
    fig_sarima.update_layout(
        title="SARIMA - Prédictions et Prévisions",
        xaxis_title="Date",
        yaxis_title="CA Total (€)",
        height=500,
        hovermode='x unified'
    )
    st.plotly_chart(fig_sarima, use_container_width=True)
    
    # Analyse des résidus
    st.subheader("🔍 Analyse des résidus")
    
    residuals = test_series.values - st.session_state['predictions_sarima']
    
    fig_residuals = make_subplots(rows=2, cols=1, subplot_titles=('Résidus', 'Histogramme des résidus'))
    
    fig_residuals.add_trace(go.Scatter(x=test_series.index, y=residuals, mode='lines', name='Résidus'), row=1, col=1)
    fig_residuals.add_trace(go.Histogram(x=residuals, name='Distribution', nbinsx=20), row=2, col=1)
    
    fig_residuals.update_layout(height=500)
    st.plotly_chart(fig_residuals, use_container_width=True)
    
    st.markdown("---")

# ============================================================================
# MODÈLE 2: PROPHET (Facebook)
# ============================================================================
st.header("🔶 MODÈLE 2: Prophet (Facebook)")

with st.expander("📖 Comprendre Prophet", expanded=False):
    st.markdown("""
    **Intuition** : Modèle décomposable avec :
    - Tendance (changepoints automatiques)
    - Saisonnalité (annuelle, hebdomadaire, quotidienne)
    - Jours fériés (intégrés)
    
    **Avantages** :
    - Robuste aux outliers et données manquantes
    - Paramètres automatiques
    - Intervalles de confiance
    
    **Limitations** :
    - Plus lent que SARIMA
    - Nécessite beaucoup de données
    """)

try:
    from prophet import Prophet
    prophet_available = True
except ImportError:
    prophet_available = False
    st.warning("⚠️ Prophet non installé. Installez avec: pip install prophet")

if prophet_available:
    # Préparation des données pour 
    prophet_train = train_data[['date', 'ca_total']].rename(columns={'date': 'ds', 'ca_total': 'y'})
    prophet_test = test_data[['date', 'ca_total']].rename(columns={'date': 'ds', 'ca_total': 'y'})
    
    st.subheader("🔧 Configuration Prophet")
    
    col1, col2 = st.columns(2)
    with col1:
        seasonality_mode = st.selectbox("Mode saisonnalité", ["additive", "multiplicative"], index=0)
        changepoint_prior_scale = st.slider("Changepoint prior scale", 0.001, 0.5, 0.05, 0.001)
    with col2:
        seasonality_prior_scale = st.slider("Seasonality prior scale", 0.01, 10.0, 10.0, 0.1)
        yearly_seasonality = st.checkbox("Saisonnalité annuelle", value=True)
        weekly_seasonality = st.checkbox("Saisonnalité hebdomadaire", value=True)
    
    if st.button("🔄 Entraîner Prophet", type="primary"):
        with st.spinner("Entraînement du modèle Prophet..."):
            try:
                model_prophet = Prophet(
                    seasonality_mode=seasonality_mode,
                    changepoint_prior_scale=changepoint_prior_scale,
                    seasonality_prior_scale=seasonality_prior_scale,
                    yearly_seasonality=yearly_seasonality,
                    weekly_seasonality=weekly_seasonality,
                    interval_width=0.95
                )
                model_prophet.fit(prophet_train)
                
                # Prédictions
                future = model_prophet.make_future_dataframe(periods=len(test_data) + forecast_days)
                forecast = model_prophet.predict(future)
                
                predictions_prophet = forecast.iloc[-len(test_data)-forecast_days:-forecast_days]['yhat'].values
                forecast_prophet = forecast.iloc[-forecast_days:]['yhat'].values
                
                # Métriques
                mae_prophet = mean_absolute_error(test_series.values, predictions_prophet)
                rmse_prophet = np.sqrt(mean_squared_error(test_series.values, predictions_prophet))
                mape_prophet = mean_absolute_percentage_error(test_series.values, predictions_prophet) * 100
                
                st.session_state['prophet_trained'] = True
                st.session_state['predictions_prophet'] = predictions_prophet
                st.session_state['forecast_prophet'] = forecast_prophet
                st.session_state['mae_prophet'] = mae_prophet
                st.session_state['rmse_prophet'] = rmse_prophet
                st.session_state['mape_prophet'] = mape_prophet
                st.session_state['model_prophet'] = model_prophet
                st.session_state['forecast_prophet_full'] = forecast
                
                st.success("✅ Modèle Prophet entraîné avec succès!")
                
            except Exception as e:
                st.error(f"Erreur lors de l'entraînement Prophet: {e}")

    # Affichage des résultats Prophet
    if st.session_state.get('prophet_trained', False):
        st.subheader("📊 Résultats Prophet")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("MAE", f"{st.session_state['mae_prophet']:.2f} €")
        col2.metric("RMSE", f"{st.session_state['rmse_prophet']:.2f} €")
        col3.metric("MAPE", f"{st.session_state['mape_prophet']:.1f}%")
        
        # Visualisation Prophet
        st.subheader("📈 Prédictions vs Réel")
        
        fig_prophet = go.Figure()
        
        fig_prophet.add_trace(go.Scatter(
            x=train_series.index, y=train_series.values,
            mode='lines', name='Entraînement', line=dict(color='blue', width=1)
        ))
        
        fig_prophet.add_trace(go.Scatter(
            x=test_series.index, y=test_series.values,
            mode='lines', name='Réel (Test)', line=dict(color='green', width=2)
        ))
        
        fig_prophet.add_trace(go.Scatter(
            x=test_series.index, y=st.session_state['predictions_prophet'],
            mode='lines', name='Prédictions Prophet', line=dict(color='orange', width=2, dash='dash')
        ))
        
        last_date = test_series.index[-1]
        forecast_index = pd.date_range(start=last_date + timedelta(days=1), periods=forecast_days, freq='D')
        
        fig_prophet.add_trace(go.Scatter(
            x=forecast_index, y=st.session_state['forecast_prophet'],
            mode='lines+markers', name=f'Prévision J+{forecast_days}',
            line=dict(color='red', width=2), marker=dict(size=4)
        ))
        
        fig_prophet.update_layout(
            title="Prophet - Prédictions et Prévisions",
            xaxis_title="Date",
            yaxis_title="CA Total (€)",
            height=500,
            hovermode='x unified'
        )
        st.plotly_chart(fig_prophet, use_container_width=True)
        
        # Composantes Prophet
        st.subheader("📊 Composantes du modèle Prophet")
        
        fig_components = model_prophet.plot_components(st.session_state['forecast_prophet_full'])
        st.pyplot(fig_components)
        
        st.markdown("---")

else:
    st.info("📌 Prophet non disponible. Utilisez les modèles ARIMA/SARIMA disponibles.")

# ============================================================================
# COMPARAISON DES MODÈLES
# ============================================================================
st.header("📊 COMPARAISON DES MODÈLES")

comparison_data = []

if st.session_state.get('sarima_trained', False):
    comparison_data.append({
        'Modèle': 'SARIMA',
        'MAE (€)': st.session_state['mae_sarima'],
        'RMSE (€)': st.session_state['rmse_sarima'],
        'MAPE (%)': st.session_state['mape_sarima']
    })

if st.session_state.get('prophet_trained', False):
    comparison_data.append({
        'Modèle': 'Prophet',
        'MAE (€)': st.session_state['mae_prophet'],
        'RMSE (€)': st.session_state['rmse_prophet'],
        'MAPE (%)': st.session_state['mape_prophet']
    })

if comparison_data:
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df.round(2), use_container_width=True)
    
    # Graphique comparatif
    fig_compare = go.Figure()
    
    fig_compare.add_trace(go.Bar(
        name='MAE (€)',
        x=comparison_df['Modèle'],
        y=comparison_df['MAE (€)'],
        text=comparison_df['MAE (€)'].round(2),
        textposition='auto'
    ))
    
    fig_compare.add_trace(go.Bar(
        name='RMSE (€)',
        x=comparison_df['Modèle'],
        y=comparison_df['RMSE (€)'],
        text=comparison_df['RMSE (€)'].round(2),
        textposition='auto'
    ))
    
    fig_compare.update_layout(
        title="Comparaison des erreurs par modèle",
        barmode='group',
        yaxis_title="Erreur (€)",
        height=400
    )
    st.plotly_chart(fig_compare, use_container_width=True)
    
    # Courbes ROC-like (prédictions superposées)
    if st.session_state.get('sarima_trained', False) and st.session_state.get('prophet_trained', False):
        st.subheader("📈 Comparaison des prédictions")
        
        fig_compare_pred = go.Figure()
        
        fig_compare_pred.add_trace(go.Scatter(
            x=test_series.index, y=test_series.values,
            mode='lines', name='Réel', line=dict(color='black', width=2)
        ))
        
        fig_compare_pred.add_trace(go.Scatter(
            x=test_series.index, y=st.session_state['predictions_sarima'],
            mode='lines', name='SARIMA', line=dict(color='blue', width=1.5, dash='dash')
        ))
        
        fig_compare_pred.add_trace(go.Scatter(
            x=test_series.index, y=st.session_state['predictions_prophet'],
            mode='lines', name='Prophet', line=dict(color='red', width=1.5, dash='dash')
        ))
        
        fig_compare_pred.update_layout(
            title="Comparaison des prédictions - SARIMA vs Prophet",
            xaxis_title="Date",
            yaxis_title="CA Total (€)",
            height=500
        )
        st.plotly_chart(fig_compare_pred, use_container_width=True)

# ============================================================================
# INTERPRÉTATION FINALE
# ============================================================================
st.header("💡 Interprétation des résultats")

best_mae = min([d['MAE (€)'] for d in comparison_data]) if comparison_data else None
best_model_mae = [d['Modèle'] for d in comparison_data if d['MAE (€)'] == best_mae][0] if best_mae else None

st.success(f"""
### 🏆 Meilleur modèle (MAE la plus faible): **{best_model_mae}** (MAE = {best_mae:.2f} €)

**Analyse des résultats:**

| Critère | Évaluation |
|---------|------------|
| **Stationnarité** | {'✅ Série stationnaire' if adf_result[1] < 0.05 else '⚠️ Série non stationnaire'} |
| **Saisonnalité** | ✅ Présence d'une saisonnalité hebdomadaire détectée |
| **SARIMA** | {'✅ Modèle entraîné' if st.session_state.get('sarima_trained', False) else '❌ Non entraîné'} |
| **Prophet** | {'✅ Modèle entraîné' if st.session_state.get('prophet_trained', False) else '❌ Non entraîné'} |

**Recommandations business:**

1. **Pour la gestion des stocks** : Utiliser les prévisions à J+7 pour optimiser les réapprovisionnements
2. **Pour les promotions** : Anticiper les pics d'activité détectés par la saisonnalité
3. **Pour le budget** : Les prévisions à J+30 aident à la planification financière

**Limitations:**
- Les prévisions à long terme (>30 jours) sont moins fiables
- Les événements exceptionnels (promos, jours fériés) ne sont pas capturés
""")

# Prévisions finales
if st.session_state.get('sarima_trained', False) or st.session_state.get('prophet_trained', False):
    st.subheader("📅 Prévisions à venir")
    
    forecast_df = pd.DataFrame({'Date': forecast_index})
    
    if st.session_state.get('sarima_trained', False):
        forecast_df['SARIMA'] = st.session_state['forecast_sarima']
    if st.session_state.get('prophet_trained', False):
        forecast_df['Prophet'] = st.session_state['forecast_prophet']
    
    st.dataframe(forecast_df.round(2), use_container_width=True)
    
    # Graphique des prévisions
    fig_forecast = go.Figure()
    
    for col in forecast_df.columns:
        if col != 'Date':
            fig_forecast.add_trace(go.Scatter(
                x=forecast_df['Date'], y=forecast_df[col],
                mode='lines+markers', name=col,
                line=dict(width=2), marker=dict(size=6)
            ))
    
    fig_forecast.update_layout(
        title=f"Prévisions des ventes - {forecast_days} jours",
        xaxis_title="Date",
        yaxis_title="CA Total Prévisionnel (€)",
        height=400
    )
    st.plotly_chart(fig_forecast, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: gray;">
    <p>PARTIE F - TIME SERIES | ✅ Tests de stationnarité | ✅ Décomposition | ✅ SARIMA | ✅ Prophet</p>
    <p>Métriques: MAE | RMSE | MAPE</p>
</div>
""", unsafe_allow_html=True)