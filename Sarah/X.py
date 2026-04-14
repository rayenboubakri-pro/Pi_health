# X.py - Competitor Price Prediction (Version Light Theme)
# Version corrigée - Design clair et professionnel

import streamlit as st
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
import plotly.express as px
import pyodbc
import re

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Competitor Price Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS - DESIGN CLAIR (LIGHT THEME)
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Main container - fond clair */
    .main {
        background-color: #f5f7fb;
    }
    
    .stApp {
        background-color: #f5f7fb;
    }
    
    /* Cartes de métriques - style clair */
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        border: 1px solid #e0e4e8;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        text-align: center;
        margin-bottom: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .metric-card .label {
        font-size: 0.8rem;
        color: #6c757d;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.3rem;
    }
    .metric-card .value {
        font-size: 2rem;
        font-weight: 700;
        color: #2c3e50;
    }

    /* Section header */
    .section-header {
        background: linear-gradient(90deg, #e8ecf1 0%, #f5f7fb 100%);
        border-left: 4px solid #4a6fa5;
        padding: 0.7rem 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 1.2rem;
        font-size: 1.1rem;
        font-weight: 600;
        color: #2c3e50;
    }

    /* Box de prédiction - hausse */
    .predict-box-up {
        background: linear-gradient(135deg, #e8f5e9, #ffffff);
        border: 2px solid #4caf50;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }
    
    /* Box de prédiction - baisse */
    .predict-box-down {
        background: linear-gradient(135deg, #ffebee, #ffffff);
        border: 2px solid #f44336;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }

    /* Tabs styling - light theme */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #e8ecf1;
        border-radius: 10px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #6c757d;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ffffff !important;
        color: #4a6fa5 !important;
        border: 1px solid #4a6fa5;
    }

    /* Badge */
    .best-badge {
        display: inline-block;
        background: #4caf50;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-left: 8px;
        color: white;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        color: #2c3e50;
    }
    
    /* Dataframe */
    .stDataFrame {
        background-color: #ffffff;
    }
    
    /* Info box */
    .stInfo {
        background-color: #e3f2fd;
    }
    
    /* Success box */
    .stSuccess {
        background-color: #e8f5e9;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# DATA LOADING & CACHING
# ─────────────────────────────────────────────
@st.cache_data(show_spinner="⏳ Chargement des données...")
def load_data():
    try:
        conn = pyodbc.connect(
            'Driver={ODBC Driver 17 for SQL Server};'
            'Server=RAYEN_BOUBAKRI,1433;'
            'Database=DW_PI;'
            'UID=talend;'
            'PWD=talend;'
            'Encrypt=no;'
            'TrustServerCertificate=yes;'
        )
        competitive = pd.read_sql("SELECT Prix, Date_Id, Produit_Concurrentiel_Id FROM dbo.Fact_Competitive", conn)
        dim_date = pd.read_sql("SELECT ID_JOURS, MONTH, NAME_DAY_WEEK FROM dbo.DIM_DATE", conn)
        dim_products = pd.read_sql("SELECT Id, Label FROM dbo.DimProducts", conn)
        conn.close()
        return competitive, dim_date, dim_products
    except Exception as e:
        st.error(f"Erreur de connexion: {e}")
        st.info("Vérifiez que le serveur SQL est démarré et accessible.", icon="⚠️")
        return None, None, None


@st.cache_data(show_spinner="⚙️ Préparation des features...")
def prepare_data(_competitive, _dim_date, _dim_products):
    if _competitive is None:
        return None, None, None, None, None, None, None
    
    competitive = _competitive.copy()
    dim_date = _dim_date.copy()
    dim_products = _dim_products.copy()

    # Nettoyage des colonnes
    competitive.columns = [col.strip() for col in competitive.columns]
    dim_date.columns = [col.strip() for col in dim_date.columns]
    dim_products.columns = [col.strip() for col in dim_products.columns]
    
    # Renommage
    col_mapping = {}
    for col in competitive.columns:
        if 'prix' in col.lower():
            col_mapping[col] = 'Prix'
        elif 'date' in col.lower():
            col_mapping[col] = 'Date_Id'
        elif 'produit' in col.lower():
            col_mapping[col] = 'Produit_Concurrentiel_Id'
    competitive = competitive.rename(columns=col_mapping)
    
    for col in dim_date.columns:
        if 'id_jours' in col.lower():
            dim_date = dim_date.rename(columns={col: 'Date_Id'})
        elif 'month' in col.lower():
            dim_date = dim_date.rename(columns={col: 'Month'})
        elif 'name_day' in col.lower():
            dim_date = dim_date.rename(columns={col: 'DayName'})
    
    for col in dim_products.columns:
        if 'id' in col.lower():
            dim_products = dim_products.rename(columns={col: 'Product_Id'})
        elif 'label' in col.lower():
            dim_products = dim_products.rename(columns={col: 'ProductName'})

    # Conversion dates
    competitive['Date_Id'] = pd.to_datetime(competitive['Date_Id'], errors='coerce')
    dim_date['Date_Id'] = pd.to_datetime(dim_date['Date_Id'], errors='coerce')

    df = competitive.merge(dim_date, on='Date_Id', how='left')
    df = df.merge(dim_products, left_on='Produit_Concurrentiel_Id', right_on='Product_Id', how='left')

    # Suppression des outliers
    Q1 = df['Prix'].quantile(0.25)
    Q3 = df['Prix'].quantile(0.75)
    IQR = Q3 - Q1
    df_clean = df[(df['Prix'] >= Q1 - 3*IQR) & (df['Prix'] <= Q3 + 3*IQR)].copy()
    df_clean = df_clean.sort_values(['Produit_Concurrentiel_Id', 'Date_Id'])
    df_clean['Date_Id'] = pd.to_datetime(df_clean['Date_Id'], errors='coerce')
    df_clean = df_clean.dropna(subset=['Date_Id'])
    df_clean = df_clean.set_index('Date_Id')

    # Feature engineering
    df_clean['Prix_Rolling_Mean_7'] = (
        df_clean.groupby('Produit_Concurrentiel_Id')['Prix']
        .rolling('7D').mean().shift(1).reset_index(level=0, drop=True)
    )
    df_clean['Prix_Rolling_Std_7'] = (
        df_clean.groupby('Produit_Concurrentiel_Id')['Prix']
        .rolling('7D').std().shift(1).reset_index(level=0, drop=True)
    )
    df_clean['Prix_Lag_1'] = df_clean.groupby('Produit_Concurrentiel_Id')['Prix'].shift(1)
    df_clean['Prix_Lag_2'] = df_clean.groupby('Produit_Concurrentiel_Id')['Prix'].shift(2)
    df_clean['Trend'] = df_clean['Prix_Lag_1'] - df_clean['Prix_Lag_2']
    
    if 'Month' in df_clean.columns:
        df_clean['Month'] = df_clean['Month'].fillna(1).astype(int)
    else:
        df_clean['Month'] = 1
    
    if 'DayName' in df_clean.columns:
        df_clean['Is_Weekend'] = df_clean['DayName'].isin(['Samedi', 'Dimanche', 'Saturday', 'Sunday']).astype(int)
    else:
        df_clean['Is_Weekend'] = 0
    
    df_clean = df_clean.reset_index()

    # Target variable
    df_clean['Future_Price'] = df_clean.groupby('Produit_Concurrentiel_Id')['Prix'].shift(-1)
    df_clean['Price_Up'] = (df_clean['Future_Price'] > df_clean['Prix']).astype(int)

    feature_cols = [
        'Prix', 'Prix_Rolling_Mean_7', 'Prix_Rolling_Std_7',
        'Prix_Lag_1', 'Prix_Lag_2', 'Trend', 'Month', 'Is_Weekend'
    ]
    
    df_clf = df_clean.dropna(subset=feature_cols + ['Price_Up'])
    
    if len(df_clf) < 100:
        st.warning("⚠️ Pas assez de données pour l'entraînement")
        return None, None, None, None, None, None, None
    
    split_date = df_clf['Date_Id'].quantile(0.8)
    train = df_clf[df_clf['Date_Id'] < split_date]
    test = df_clf[df_clf['Date_Id'] >= split_date]

    X_train = train[feature_cols].fillna(0)
    y_train = train['Price_Up']
    X_test = test[feature_cols].fillna(0)
    y_test = test['Price_Up']

    return df_clean, X_train, y_train, X_test, y_test, feature_cols, dim_products


@st.cache_resource(show_spinner="🌲 Entraînement Random Forest...")
def train_rf(_X_train, _y_train):
    if _X_train is None:
        return None
    rf = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(_X_train, _y_train)
    return rf


@st.cache_resource(show_spinner="📈 Entraînement Logistic Regression...")
def train_lr(_X_train, _y_train):
    if _X_train is None:
        return None, None
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(_X_train)
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_scaled, _y_train)
    return lr, scaler


# ─────────────────────────────────────────────
# HELPER: classification report → DataFrame
# ─────────────────────────────────────────────
def report_to_df(y_true, y_pred):
    report = classification_report(y_true, y_pred, output_dict=True)
    rows = []
    for k, v in report.items():
        if isinstance(v, dict):
            rows.append({'Classe': k,
                         'Precision': round(v['precision']*100, 2),
                         'Recall': round(v['recall']*100, 2),
                         'F1-Score': round(v['f1-score']*100, 2),
                         'Support': int(v['support'])})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")
    st.info("📊 Les modèles sont entraînés automatiquement au démarrage.", icon="ℹ️")
    st.markdown("---")
    st.markdown("**Stack technique**")
    st.markdown("- 🐍 Python / Scikit-learn\n- 📊 Plotly\n- 🌐 Streamlit\n- 🗄️ SQL Server")
    st.markdown("---")
    st.caption("Competitor Price Prediction © 2025")

# ─────────────────────────────────────────────
# MAIN TITLE
# ─────────────────────────────────────────────
st.markdown("# 📊 Système de Prédiction des Prix Concurrents")
st.markdown("Analyse comparative **Random Forest** vs **Logistic Regression** + prédiction en temps réel")
st.markdown("---")

# ─────────────────────────────────────────────
# LOAD & TRAIN
# ─────────────────────────────────────────────
competitive, dim_date, dim_products = load_data()

if competitive is None:
    st.stop()

df_clean, X_train, y_train, X_test, y_test, feature_cols, dim_products_clean = prepare_data(
    competitive, dim_date, dim_products
)

if df_clean is None:
    st.stop()

rf_model = train_rf(X_train, y_train)
lr_model, scaler = train_lr(X_train, y_train)

if rf_model is None:
    st.error("❌ Erreur lors de l'entraînement des modèles")
    st.stop()

# Prédictions
rf_pred = rf_model.predict(X_test)
lr_pred = lr_model.predict(scaler.transform(X_test))

# Métriques
metrics = {
    'rf': {
        'accuracy': accuracy_score(y_test, rf_pred),
        'precision': precision_score(y_test, rf_pred, zero_division=0),
        'recall': recall_score(y_test, rf_pred, zero_division=0),
        'f1': f1_score(y_test, rf_pred, zero_division=0),
    },
    'lr': {
        'accuracy': accuracy_score(y_test, lr_pred),
        'precision': precision_score(y_test, lr_pred, zero_division=0),
        'recall': recall_score(y_test, lr_pred, zero_division=0),
        'f1': f1_score(y_test, lr_pred, zero_division=0),
    }
}

# Best model selection
if metrics['rf']['f1'] > metrics['lr']['f1']:
    best_model_name = "Random Forest"
    best_model = rf_model
    use_scaler = False
elif metrics['lr']['f1'] > metrics['rf']['f1']:
    best_model_name = "Logistic Regression"
    best_model = lr_model
    use_scaler = True
else:
    if metrics['rf']['accuracy'] >= metrics['lr']['accuracy']:
        best_model_name = "Random Forest"
        best_model = rf_model
        use_scaler = False
    else:
        best_model_name = "Logistic Regression"
        best_model = lr_model
        use_scaler = True

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🌲 Random Forest",
    "📈 Logistic Regression",
    "⚖️ Comparaison",
    "🔮 Prédiction Produit",
])

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — RANDOM FOREST
# ═══════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("## 🌲 Random Forest Classifier")
    st.markdown("**Configuration :** `n_estimators=300`, `max_depth=15`")
    st.markdown("---")

    # Métriques
    c1, c2, c3, c4 = st.columns(4)
    for col, label, val in [
        (c1, "Accuracy", metrics['rf']['accuracy']),
        (c2, "Precision", metrics['rf']['precision']),
        (c3, "Recall", metrics['rf']['recall']),
        (c4, "F1-Score", metrics['rf']['f1']),
    ]:
        col.markdown(f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value">{val*100:.2f}%</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Classification report
    rf_report_df = report_to_df(y_test, rf_pred)
    st.dataframe(rf_report_df, use_container_width=True, hide_index=True)

    # Visualisations
    st.markdown('<div class="section-header">📊 Visualisations</div>', unsafe_allow_html=True)

    col_l, col_r = st.columns(2)

    with col_l:
        # Matrice de confusion
        cm = confusion_matrix(y_test, rf_pred)
        fig_cm = px.imshow(
            cm, text_auto=True, color_continuous_scale='Blues',
            labels=dict(x="Prédit", y="Réel"),
            x=["Baisse (0)", "Hausse (1)"],
            y=["Baisse (0)", "Hausse (1)"],
            title="Matrice de Confusion"
        )
        fig_cm.update_layout(
            plot_bgcolor='white', paper_bgcolor='white',
            font_color='#2c3e50', title_font_size=14
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_r:
        # Feature Importance
        fi = pd.DataFrame({
            'Feature': feature_cols,
            'Importance': rf_model.feature_importances_
        }).sort_values('Importance', ascending=True)

        fig_fi = px.bar(
            fi, x='Importance', y='Feature', orientation='h',
            color='Importance', color_continuous_scale='Blues',
            title="Importance des Features"
        )
        fig_fi.update_layout(
            plot_bgcolor='white', paper_bgcolor='white',
            font_color='#2c3e50', title_font_size=14,
            coloraxis_showscale=False, yaxis_title=""
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    # ROC Curve
    rf_proba = rf_model.predict_proba(X_test)[:, 1]
    fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)
    roc_auc_rf = auc(fpr_rf, tpr_rf)

    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(
        x=fpr_rf, y=tpr_rf, mode='lines',
        name=f'RF AUC = {roc_auc_rf:.3f}',
        line=dict(color='#4a6fa5', width=2.5)
    ))
    fig_roc.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode='lines', name='Aléatoire',
        line=dict(color='gray', dash='dash')
    ))
    fig_roc.update_layout(
        title="Courbe ROC",
        xaxis_title="Taux de Faux Positifs",
        yaxis_title="Taux de Vrais Positifs",
        plot_bgcolor='white', paper_bgcolor='white',
        font_color='#2c3e50'
    )
    st.plotly_chart(fig_roc, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — LOGISTIC REGRESSION
# ═══════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("## 📈 Logistic Regression Classifier")
    st.markdown("**Configuration :** `max_iter=1000`, `StandardScaler`")
    st.markdown("---")

    # Métriques
    c1, c2, c3, c4 = st.columns(4)
    for col, label, val in [
        (c1, "Accuracy", metrics['lr']['accuracy']),
        (c2, "Precision", metrics['lr']['precision']),
        (c3, "Recall", metrics['lr']['recall']),
        (c4, "F1-Score", metrics['lr']['f1']),
    ]:
        col.markdown(f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value">{val*100:.2f}%</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Classification report
    lr_report_df = report_to_df(y_test, lr_pred)
    st.dataframe(lr_report_df, use_container_width=True, hide_index=True)

    # Visualisations
    st.markdown('<div class="section-header">📊 Visualisations</div>', unsafe_allow_html=True)

    col_l, col_r = st.columns(2)

    with col_l:
        cm_lr = confusion_matrix(y_test, lr_pred)
        fig_cm_lr = px.imshow(
            cm_lr, text_auto=True, color_continuous_scale='Oranges',
            labels=dict(x="Prédit", y="Réel"),
            x=["Baisse (0)", "Hausse (1)"],
            y=["Baisse (0)", "Hausse (1)"],
            title="Matrice de Confusion"
        )
        fig_cm_lr.update_layout(
            plot_bgcolor='white', paper_bgcolor='white',
            font_color='#2c3e50', title_font_size=14
        )
        st.plotly_chart(fig_cm_lr, use_container_width=True)

    with col_r:
        # Coefficients
        coef_df = pd.DataFrame({
            'Feature': feature_cols,
            'Coefficient': lr_model.coef_[0]
        }).sort_values('Coefficient', ascending=True)

        fig_coef = go.Figure(go.Bar(
            x=coef_df['Coefficient'], y=coef_df['Feature'],
            orientation='h',
            marker_color=['#4caf50' if x > 0 else '#f44336' for x in coef_df['Coefficient']]
        ))
        fig_coef.update_layout(
            title="Coefficients",
            plot_bgcolor='white', paper_bgcolor='white',
            font_color='#2c3e50', yaxis_title=""
        )
        st.plotly_chart(fig_coef, use_container_width=True)

    # ROC Curve
    lr_proba = lr_model.predict_proba(scaler.transform(X_test))[:, 1]
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_proba)
    roc_auc_lr = auc(fpr_lr, tpr_lr)

    fig_roc_lr = go.Figure()
    fig_roc_lr.add_trace(go.Scatter(
        x=fpr_lr, y=tpr_lr, mode='lines',
        name=f'LR AUC = {roc_auc_lr:.3f}',
        line=dict(color='#f7a646', width=2.5)
    ))
    fig_roc_lr.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode='lines', name='Aléatoire',
        line=dict(color='gray', dash='dash')
    ))
    fig_roc_lr.update_layout(
        title="Courbe ROC",
        xaxis_title="Taux de Faux Positifs",
        yaxis_title="Taux de Vrais Positifs",
        plot_bgcolor='white', paper_bgcolor='white',
        font_color='#2c3e50'
    )
    st.plotly_chart(fig_roc_lr, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — COMPARAISON (CORRIGÉE - ERREUR RADAR FIXED)
# ═══════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("## ⚖️ Comparaison des Modèles")
    st.markdown("---")

    st.markdown(f"### 🏆 Modèle sélectionné : **{best_model_name}**")
    st.markdown("---")

    # Tableau comparatif
    comparison_df = pd.DataFrame({
        'Modèle': ['🌲 Random Forest', '📈 Logistic Regression'],
        'Accuracy (%)': [metrics['rf']['accuracy']*100, metrics['lr']['accuracy']*100],
        'Precision (%)': [metrics['rf']['precision']*100, metrics['lr']['precision']*100],
        'Recall (%)': [metrics['rf']['recall']*100, metrics['lr']['recall']*100],
        'F1-Score (%)': [metrics['rf']['f1']*100, metrics['lr']['f1']*100],
    })

    st.dataframe(comparison_df.round(2), use_container_width=True, hide_index=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # Radar chart - VERSION CORRIGÉE (sans fillcolor problématique)
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    rf_vals = [metrics['rf']['accuracy']*100, metrics['rf']['precision']*100,
               metrics['rf']['recall']*100, metrics['rf']['f1']*100]
    lr_vals = [metrics['lr']['accuracy']*100, metrics['lr']['precision']*100,
               metrics['lr']['recall']*100, metrics['lr']['f1']*100]

    fig_radar = go.Figure()
    
    # Random Forest trace
    fig_radar.add_trace(go.Scatterpolar(
        r=rf_vals + [rf_vals[0]],
        theta=categories + [categories[0]],
        fill='toself',
        name='Random Forest',
        line_color='#4a6fa5',
        fillcolor='rgba(74, 111, 165, 0.3)',
        opacity=0.7
    ))
    
    # Logistic Regression trace
    fig_radar.add_trace(go.Scatterpolar(
        r=lr_vals + [lr_vals[0]],
        theta=categories + [categories[0]],
        fill='toself',
        name='Logistic Regression',
        line_color='#f7a646',
        fillcolor='rgba(247, 166, 70, 0.3)',
        opacity=0.7
    ))
    
    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[60, 90], color='#6c757d'),
            bgcolor='white'
        ),
        paper_bgcolor='white',
        font_color='#2c3e50',
        title="Comparaison Radar des Métriques (%)",
        legend=dict(bgcolor='white')
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # Bar chart
    fig_bar = go.Figure()
    
    fig_bar.add_trace(go.Bar(
        name='Random Forest',
        x=categories,
        y=rf_vals,
        marker_color='#4a6fa5',
        text=[f'{v:.1f}%' for v in rf_vals],
        textposition='outside'
    ))
    
    fig_bar.add_trace(go.Bar(
        name='Logistic Regression',
        x=categories,
        y=lr_vals,
        marker_color='#f7a646',
        text=[f'{v:.1f}%' for v in lr_vals],
        textposition='outside'
    ))
    
    fig_bar.update_layout(
        barmode='group',
        title="Comparaison des Métriques (%)",
        plot_bgcolor='white',
        paper_bgcolor='white',
        font_color='#2c3e50',
        yaxis=dict(range=[60, 90])
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # ROC comparées
    fig_roc_cmp = go.Figure()
    fig_roc_cmp.add_trace(go.Scatter(
        x=fpr_rf, y=tpr_rf, mode='lines',
        name=f'Random Forest (AUC={roc_auc_rf:.3f})',
        line=dict(color='#4a6fa5', width=2.5)
    ))
    fig_roc_cmp.add_trace(go.Scatter(
        x=fpr_lr, y=tpr_lr, mode='lines',
        name=f'Logistic Regression (AUC={roc_auc_lr:.3f})',
        line=dict(color='#f7a646', width=2.5)
    ))
    fig_roc_cmp.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode='lines', name='Aléatoire',
        line=dict(color='gray', dash='dash')
    ))
    fig_roc_cmp.update_layout(
        title="Courbes ROC Comparées",
        xaxis_title="Taux de Faux Positifs",
        yaxis_title="Taux de Vrais Positifs",
        plot_bgcolor='white', paper_bgcolor='white',
        font_color='#2c3e50'
    )
    st.plotly_chart(fig_roc_cmp, use_container_width=True)

    # Conclusion
    st.markdown("### 📌 Conclusion")
    if metrics['rf']['f1'] > metrics['lr']['f1']:
        st.success(f"✅ **Random Forest** a le meilleur F1-Score : `{metrics['rf']['f1']*100:.2f}%`")
    elif metrics['lr']['f1'] > metrics['rf']['f1']:
        st.success(f"✅ **Logistic Regression** a le meilleur F1-Score : `{metrics['lr']['f1']*100:.2f}%`")
    else:
        st.info("➡️ Les deux modèles ont des performances équivalentes.")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 4 — PRÉDICTION PRODUIT
# ═══════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("## 🔮 Prédiction par Produit")
    st.markdown(f"**Modèle utilisé :** {best_model_name}")
    st.markdown("---")

    col_search, col_info = st.columns([3, 1])
    with col_search:
        product_search = st.text_input(
            "🔍 Rechercher un produit",
            placeholder="Ex: lait, crème, shampooing...",
            help="Tapez un mot-clé pour chercher un produit concurrent."
        )
    with col_info:
        st.metric("Produits disponibles", f"{len(dim_products_clean):,}")

    if product_search:
        matching = dim_products_clean[
            dim_products_clean['ProductName'].str.lower().str.contains(product_search.lower(), na=False)
        ].drop_duplicates(subset=['ProductName'])

        if len(matching) == 0:
            st.error(f"❌ Aucun produit trouvé pour : **'{product_search}'**")
        else:
            if len(matching) > 1:
                selected_name = st.selectbox(
                    f"✅ {len(matching)} produit(s) trouvé(s) — Sélectionnez :",
                    matching['ProductName'].tolist()
                )
            else:
                selected_name = matching.iloc[0]['ProductName']
                st.success(f"✅ Produit trouvé : **{selected_name}**")

            selected_row = matching[matching['ProductName'] == selected_name].iloc[0]
            product_id = selected_row['Product_Id']

            product_data = df_clean[df_clean['Produit_Concurrentiel_Id'] == product_id].copy()

            if len(product_data) < 3:
                st.warning("⚠️ Pas assez de données historiques pour ce produit.")
            else:
                product_data = product_data.sort_values('Date_Id').ffill().fillna(0)
                latest = product_data.iloc[-1]

                features = np.array([[
                    latest.get('Prix', 0),
                    latest.get('Prix_Rolling_Mean_7', 0),
                    latest.get('Prix_Rolling_Std_7', 0),
                    latest.get('Prix_Lag_1', 0),
                    latest.get('Prix_Lag_2', 0),
                    latest.get('Trend', 0),
                    latest.get('Month', 1),
                    latest.get('Is_Weekend', 0),
                ]])
                features = np.nan_to_num(features)
                feat_input = scaler.transform(features) if use_scaler else features

                prediction = best_model.predict(feat_input)[0]
                confidence = best_model.predict_proba(feat_input)[0]

                st.markdown("---")

                # Données actuelles
                st.markdown("### 📊 Données actuelles")
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Prix actuel", f"{latest.get('Prix', 0):.2f} DT")
                m2.metric("Moy. 7 jours", f"{latest.get('Prix_Rolling_Mean_7', 0):.2f} DT")
                m3.metric("Volatilité", f"{latest.get('Prix_Rolling_Std_7', 0):.2f} DT")
                m4.metric("Mois", int(latest.get('Month', 1)))
                m5.metric("Weekend", "OUI" if latest.get('Is_Weekend', 0) else "NON")

                st.markdown("---")

                # Résultat prédiction
                st.markdown("### 🎯 Résultat de Prédiction")

                if prediction == 1:
                    conf_val = confidence[1] * 100
                    st.markdown(f"""
                    <div class="predict-box-up">
                        <div style="font-size:2.5rem">📈</div>
                        <div style="font-size:1.4rem;font-weight:700;color:#4caf50;margin:0.5rem 0">
                            LE PRIX CONCURRENT EST SUSCEPTIBLE D'AUGMENTER
                        </div>
                        <div style="font-size:1.1rem;color:#6c757d">
                            Confiance : <strong style="color:#4caf50">{conf_val:.1f}%</strong>
                        </div>
                        <div style="margin-top:1rem;color:#6c757d;font-size:0.9rem">
                            💡 Recommandation : envisager un ajustement stratégique des prix.
                        </div>
                    </div>""", unsafe_allow_html=True)
                else:
                    conf_val = confidence[0] * 100
                    st.markdown(f"""
                    <div class="predict-box-down">
                        <div style="font-size:2.5rem">📉</div>
                        <div style="font-size:1.4rem;font-weight:700;color:#f44336;margin:0.5rem 0">
                            LE PRIX CONCURRENT EST SUSCEPTIBLE DE BAISSER
                        </div>
                        <div style="font-size:1.1rem;color:#6c757d">
                            Confiance : <strong style="color:#f44336">{conf_val:.1f}%</strong>
                        </div>
                        <div style="margin-top:1rem;color:#6c757d;font-size:0.9rem">
                            💡 Recommandation : surveiller le marché avant toute décision.
                        </div>
                    </div>""", unsafe_allow_html=True)

                # Jauge de confiance
                conf_pct = confidence[prediction] * 100
                color_gauge = "#4caf50" if prediction == 1 else "#f44336"
                
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=conf_pct,
                    number={'suffix': '%', 'font': {'color': color_gauge, 'size': 40}},
                    title={'text': "Niveau de Confiance", 'font': {'color': '#2c3e50'}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickcolor': '#6c757d'},
                        'bar': {'color': color_gauge},
                        'bgcolor': '#f5f7fb',
                        'bordercolor': '#e0e4e8',
                        'steps': [
                            {'range': [0, 50], 'color': '#ffebee'},
                            {'range': [50, 75], 'color': '#fff3e0'},
                            {'range': [75, 100], 'color': '#e8f5e9'},
                        ],
                        'threshold': {
                            'line': {'color': '#2c3e50', 'width': 2},
                            'thickness': 0.75,
                            'value': 75
                        }
                    }
                ))
                fig_gauge.update_layout(
                    paper_bgcolor='#f5f7fb',
                    font_color='#2c3e50',
                    height=300
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

                # Historique
                st.markdown("### 📅 Historique des Prix")
                hist = product_data[['Date_Id', 'Prix']].tail(60).copy()
                hist['Date_Id'] = pd.to_datetime(hist['Date_Id'])
                hist = hist.sort_values('Date_Id')

                fig_hist = go.Figure()
                fig_hist.add_trace(go.Scatter(
                    x=hist['Date_Id'], y=hist['Prix'],
                    mode='lines+markers', name='Prix',
                    line=dict(color='#4a6fa5', width=2),
                    marker=dict(size=4)
                ))
                
                fig_hist.update_layout(
                    title=f"Évolution des prix — {selected_name}",
                    xaxis_title="Date",
                    yaxis_title="Prix (DT)",
                    plot_bgcolor='white',
                    paper_bgcolor='white',
                    font_color='#2c3e50'
                )
                st.plotly_chart(fig_hist, use_container_width=True)