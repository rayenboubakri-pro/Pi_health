# main_dashboard.py
# Tableau de bord principal - Navigation vers tous les modules

import streamlit as st
import subprocess
import sys
import os
from pathlib import Path
import importlib.util
import pandas as pd
from datetime import datetime

# Configuration de la page
st.set_page_config(
    page_title="Professional Analytics Suite",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CSS PERSONNALISÉ
# ============================================================================
st.markdown("""
<style>
    /* Header principal */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .main-header h1 {
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    
    .main-header p {
        font-size: 1.1rem;
        opacity: 0.9;
    }
    
    /* Cartes de navigation */
    .nav-card {
        background: linear-gradient(135deg, #fff 0%, #f8f9fa 100%);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 0.5rem;
        text-align: center;
        cursor: pointer;
        transition: transform 0.3s, box-shadow 0.3s;
        border: 1px solid #e0e0e0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    .nav-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 20px rgba(0,0,0,0.15);
    }
    
    .nav-card h3 {
        color: #333;
        margin: 0.5rem 0;
    }
    
    .nav-card p {
        color: #666;
        font-size: 0.9rem;
    }
    
    .nav-icon {
        font-size: 3rem;
    }
    
    /* Section stats */
    .stat-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        padding: 1rem;
        color: white;
        text-align: center;
    }
    
    .stat-number {
        font-size: 2rem;
        font-weight: bold;
    }
    
    .stat-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        color: #666;
        border-top: 1px solid #e0e0e0;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# HEADER
# ============================================================================
st.markdown("""
<div class="main-header">
    <h1>🏢 Professional Analytics Suite</h1>
    <p>Solution intégrée d'analyse et de prévision pour la distribution cosmétique</p>
    <p>🎯 Machine Learning | Time Series | IA Conversationnelle | Business Intelligence</p>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# STATISTIQUES RAPIDES
# ============================================================================
st.markdown("## 📊 Vue d'ensemble")

# Compter les modules disponibles
modules = {
    "anomalie": {"path": "anomalie/anomalydet.py", "name": "Détection Anomalies"},
    "deep": {"path": "deep/rupture.py", "name": "Rupture de Stock"},
    "hasna": {"path": "Hasna/CAparproduit.py", "name": "Prédiction CA"},
    "noursine": {"path": "Noursine/Clustering.py", "name": "Clustering Produits"},
    "noursine_seg": {"path": "Noursine/segmentation_clients.py", "name": "Segmentation Clients"},
    "sarah": {"path": "Sarah/X.py", "name": "Prix Concurrents"},
    "times_achats": {"path": "TimeS/Ts_achats.py", "name": "Prévision Achats"},
    "times_ventes": {"path": "TimeS/Ts_ventes.py", "name": "Prévision Ventes"},
    "chatbot": {"path": "analyser.py", "name": "Assistant IA"},
    "dataviz": {"path": "data_viewer.py", "name": "Visualisation Data"}
}

available_modules = {}
for key, info in modules.items():
    if os.path.exists(info["path"]):
        available_modules[key] = info

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">📊</div>
        <div class="stat-label">Modules disponibles</div>
        <div class="stat-number" style="font-size: 1.5rem;">{}</div>
    </div>
    """.format(len(available_modules)), unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">🤖</div>
        <div class="stat-label">Modèles ML</div>
        <div class="stat-number" style="font-size: 1.5rem;">6+</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">📈</div>
        <div class="stat-label">Prévisions temps réel</div>
        <div class="stat-number" style="font-size: 1.5rem;">4</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="stat-card">
        <div class="stat-number">💬</div>
        <div class="stat-label">Assistant IA</div>
        <div class="stat-number" style="font-size: 1.5rem;">Ollama</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ============================================================================
# NAVIGATION PRINCIPALE - CATÉGORIES
# ============================================================================
st.markdown("## 🗂️ Navigation par catégorie")

# Créer des onglets pour organiser
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Business Intelligence", 
    "🤖 Machine Learning", 
    "📈 Time Series", 
    "🎯 Analyse Avancée",
    "💬 Assistant IA"
])

# ============================================================================
# TAB 1: BUSINESS INTELLIGENCE
# ============================================================================
with tab1:
    st.markdown("### 📊 Business Intelligence & Data Visualization")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="nav-card" onclick="window.location.href='?page=data_viewer'">
            <div class="nav-icon">📊</div>
            <h3>Visualisation de Données</h3>
            <p>Exploration interactive des données avec filtres et graphiques dynamiques</p>
            <p style="color: #667eea;">📁 data_viewer.py</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🚀 Lancer Visualisation", key="btn_dataviz", use_container_width=True):
            st.session_state['page'] = 'data_viewer'
            st.rerun()
    
    with col2:
        st.markdown("""
        <div class="nav-card">
            <div class="nav-icon">📦</div>
            <h3>Tableaux de Bord</h3>
            <p>KPIs, métriques et indicateurs de performance</p>
            <p style="color: #667eea;">Multiples sources</p>
        </div>
        """, unsafe_allow_html=True)

# ============================================================================
# TAB 2: MACHINE LEARNING
# ============================================================================
with tab2:
    st.markdown("### 🤖 Machine Learning & Détection")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Détection de produits risqués
        st.markdown("""
        <div class="nav-card">
            <div class="nav-icon">⚠️</div>
            <h3>Détection de Produits Risqués</h3>
            <p>Identification des produits à risque avec algorithmes d'anomalie</p>
            <p style="color: #667eea;">📁 anomalie/anomalydet.py</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🔍 Lancer Détection Anomalies", key="btn_anomaly", use_container_width=True):
            st.session_state['page'] = 'anomalie'
            st.rerun()
        
        st.markdown("---")
        
        # Rupture de stock
        st.markdown("""
        <div class="nav-card">
            <div class="nav-icon">📦⚠️</div>
            <h3>Produits à Risque de Rupture</h3>
            <p>Prédiction et anticipation des ruptures de stock</p>
            <p style="color: #667eea;">📁 deep/rupture.py</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("📊 Analyser Ruptures", key="btn_rupture", use_container_width=True):
            st.session_state['page'] = 'rupture'
            st.rerun()
    
    with col2:
        # Clustering produits
        st.markdown("""
        <div class="nav-card">
            <div class="nav-icon">🔬</div>
            <h3>Clustering Produits</h3>
            <p>Segmentation automatique des produits par comportement</p>
            <p style="color: #667eea;">📁 Noursine/Clustering.py</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🎯 Lancer Clustering", key="btn_clustering", use_container_width=True):
            st.session_state['page'] = 'clustering'
            st.rerun()
        
        st.markdown("---")
        
        # Segmentation clients RFM
        st.markdown("""
        <div class="nav-card">
            <div class="nav-icon">👥</div>
            <h3>Segmentation Clients RFM</h3>
            <p>K-Means vs DBSCAN pour la segmentation clientèle</p>
            <p style="color: #667eea;">📁 Noursine/segmentation_clients.py</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("👥 Segmenter Clients", key="btn_segmentation", use_container_width=True):
            st.session_state['page'] = 'segmentation'
            st.rerun()

# ============================================================================
# TAB 3: TIME SERIES
# ============================================================================
with tab3:
    st.markdown("### 📈 Time Series & Prévisions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Prédiction CA par produit
        st.markdown("""
        <div class="nav-card">
            <div class="nav-icon">💰</div>
            <h3>Prédiction CA Mensuel</h3>
            <p>Prévision du Chiffre d'Affaires par produit</p>
            <p style="color: #667eea;">📁 Hasna/CAparproduit.py</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("📈 Prédire CA", key="btn_ca_produit", use_container_width=True):
            st.session_state['page'] = 'ca_produit'
            st.rerun()
        
        st.markdown("---")
        
        # Prévision achats fournisseurs
        st.markdown("""
        <div class="nav-card">
            <div class="nav-icon">📦📊</div>
            <h3>Prévision Achats Fournisseurs</h3>
            <p>Holt-Winters + ETS pour les achats</p>
            <p style="color: #667eea;">📁 TimeS/Ts_achats.py</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("📊 Prévoir Achats", key="btn_ts_achats", use_container_width=True):
            st.session_state['page'] = 'ts_achats'
            st.rerun()
    
    with col2:
        # Prédiction ventes quotidiennes
        st.markdown("""
        <div class="nav-card">
            <div class="nav-icon">📈</div>
            <h3>Prédiction Ventes Quotidiennes</h3>
            <p>Modèles SARIMA et Prophet pour les ventes</p>
            <p style="color: #667eea;">📁 TimeS/Ts_ventes.py</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🎯 Prédire Ventes", key="btn_ts_ventes", use_container_width=True):
            st.session_state['page'] = 'ts_ventes'
            st.rerun()
        
        st.markdown("---")
        
        # Prix concurrents
        st.markdown("""
        <div class="nav-card">
            <div class="nav-icon">🏷️</div>
            <h3>Prédiction Prix Concurrents</h3>
            <p>Analyse et prédiction des prix compétiteurs</p>
            <p style="color: #667eea;">📁 Sarah/X.py</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🏷️ Analyser Prix", key="btn_competitor", use_container_width=True):
            st.session_state['page'] = 'competitor'
            st.rerun()

# ============================================================================
# TAB 4: ANALYSE AVANCÉE
# ============================================================================
with tab4:
    st.markdown("### 🎯 Analyses Spécifiques")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="nav-card">
            <div class="nav-icon">📊</div>
            <h3>Dashboard Analytics</h3>
            <p>Dashboard professionnel avec graphiques interactifs</p>
            <p style="color: #667eea;">Accès rapide</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="nav-card">
            <div class="nav-icon">📋</div>
            <h3>Rapports Exportables</h3>
            <p>Génération de rapports PDF/Excel</p>
            <p style="color: #667eea;">Multi-format</p>
        </div>
        """, unsafe_allow_html=True)

# ============================================================================
# TAB 5: ASSISTANT IA
# ============================================================================
with tab5:
    st.markdown("### 💬 Assistant IA Conversationnel")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class="nav-card">
            <div class="nav-icon">🤖</div>
            <h3>Chatbot Pro avec SQL Dynamique</h3>
            <p>Assistant intelligent pour interroger vos données en langage naturel</p>
            <p>✨ Génération SQL automatique</p>
            <p>✨ Analyse multi-domaine</p>
            <p>✨ Réponses en français/anglais/arabe</p>
            <p style="color: #667eea;">📁 analyser.py</p>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("💬 Ouvrir Assistant IA", key="btn_chatbot", use_container_width=True, type="primary"):
            st.session_state['page'] = 'chatbot'
            st.rerun()
    
    with col2:
        st.info("""
        **💡 Questions suggérées:**
        - Quel est le CA total ?
        - Top 5 des produits
        - Analyse des ventes par catégorie
        - Recommandations stratégiques
        """)

# ============================================================================
# SECTION RAPIDE - ACCÈS DIRECT
# ============================================================================
st.markdown("---")
st.markdown("## ⚡ Accès Rapide")

# Boutons d'accès direct
quick_access_cols = st.columns(5)

quick_modules = [
    ("📊 Data Viewer", "data_viewer"),
    ("⚠️ Anomalies", "anomalie"),
    ("📦 Rupture", "rupture"),
    ("🔬 Clustering", "clustering"),
    ("💬 Chatbot", "chatbot")
]

for idx, (label, key) in enumerate(quick_modules):
    with quick_access_cols[idx % 5]:
        if st.button(label, key=f"quick_{key}", use_container_width=True):
            st.session_state['page'] = key
            st.rerun()

# ============================================================================
# FONCTION D'EXÉCUTION DES MODULES
# ============================================================================
def run_module(module_path):
    """Exécute un module Python dans le même processus"""
    try:
        # Vérifier si le fichier existe
        if not os.path.exists(module_path):
            st.error(f"❌ Fichier non trouvé: {module_path}")
            return
        
        # Importer et exécuter le module
        spec = importlib.util.spec_from_file_location("module", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        
        # Appeler la fonction main si elle existe
        if hasattr(module, 'main'):
            module.main()
        else:
            st.warning(f"⚠️ Le module {module_path} n'a pas de fonction main()")
            
    except Exception as e:
        st.error(f"❌ Erreur lors de l'exécution: {str(e)}")
        
        # Alternative: ouvrir dans un nouvel onglet avec streamlit run
        st.info(f"💡 Vous pouvez aussi lancer manuellement: `streamlit run {module_path}`")
        
        if st.button(f"🚀 Lancer {module_path} en externe"):
            subprocess.Popen(["streamlit", "run", module_path])

# ============================================================================
# ROUTAGE DES PAGES
# ============================================================================
if 'page' in st.session_state:
    page = st.session_state['page']
    
    # Mapping des pages
    page_mapping = {
        'data_viewer': 'data_viewer.py',
        'anomalie': 'anomalie/anomalydet.py',
        'rupture': 'deep/rupture.py',
        'ca_produit': 'Hasna/CAparproduit.py',
        'clustering': 'Noursine/Clustering.py',
        'segmentation': 'Noursine/segmentation_clients.py',
        'competitor': 'Sarah/X.py',
        'ts_achats': 'TimeS/Ts_achats.py',
        'ts_ventes': 'TimeS/Ts_ventes.py',
        'chatbot': 'analyser.py'
    }
    
    if page in page_mapping:
        st.markdown("---")
        st.markdown(f"### 📍 Module: {page_mapping[page]}")
        
        # Bouton retour
        if st.button("← Retour au tableau de bord", use_container_width=True):
            del st.session_state['page']
            st.rerun()
        
        st.markdown("---")
        
        # Exécuter le module
        run_module(page_mapping[page])
    else:
        st.warning(f"Page non reconnue: {page}")

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("""
<div class="footer">
    <p>🏢 Professional Analytics Suite v1.0 | Powered by Streamlit & Ollama</p>
    <p>📊 Modules: BI | ML | Time Series | IA | Data Visualization</p>
    <p>🎯 Projet Intégré - Analyse et Prévision pour la Distribution Cosmétique</p>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
if 'page' not in st.session_state:
    st.session_state['page'] = None