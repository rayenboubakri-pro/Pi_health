import streamlit as st
import pandas as pd
import numpy as np
import requests
import json
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import io
import time
import subprocess
import sys
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

# Configuration de la page
st.set_page_config(
    page_title="AI Agent Pharma - Ollama Local",
    page_icon="💊",
    layout="wide"
)

# Style CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4, #45B7D1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem;
        margin-bottom: 2rem;
        font-weight: 800;
    }
    
    .ollama-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .local-badge {
        background: linear-gradient(90deg, #4CAF50, #8BC34A);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        display: inline-block;
        font-weight: bold;
        margin: 0.2rem;
    }
    
    .insight-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid #4ECDC4;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# Titre principal
st.markdown('<div class="main-header">🧠 AI Pharma Analyzer - Ollama Local 100% Gratuit</div>', unsafe_allow_html=True)

# Classe pour gérer Ollama
class OllamaManager:
    def __init__(self):
        self.base_url = "http://localhost:11434"
        self.available_models = []
        self.current_model = "llama2"
        
    def check_ollama_status(self):
        """Vérifier si Ollama est en cours d'exécution"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                self.available_models = [model["name"] for model in models]
                return True, "✅ Ollama est en cours d'exécution"
        except requests.exceptions.ConnectionError:
            return False, "❌ Ollama n'est pas démarré"
        except Exception as e:
            return False, f"❌ Erreur: {str(e)}"
        
        return False, "❌ Ollama n'est pas disponible"
    
    def start_ollama_server(self):
        """Démarrer le serveur Ollama"""
        try:
            # Essayer de démarrer Ollama
            if sys.platform == "win32":
                subprocess.Popen(["ollama", "serve"], creationflags=subprocess.CREATE_NEW_CONSOLE)
            else:
                subprocess.Popen(["ollama", "serve"], start_new_session=True)
            
            time.sleep(3)  # Attendre que le serveur démarre
            return True, "🔄 Ollama démarre en arrière-plan..."
        except Exception as e:
            return False, f"❌ Impossible de démarrer Ollama: {str(e)}"
    
    def pull_model(self, model_name: str):
        """Télécharger un modèle"""
        try:
            process = subprocess.Popen(
                ["ollama", "pull", model_name],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            # Créer une barre de progression
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i in range(100):
                time.sleep(0.5)
                progress_bar.progress(i + 1)
                status_text.text(f"Téléchargement... {i+1}%")
            
            stdout, stderr = process.communicate()
            
            if process.returncode == 0:
                return True, f"✅ Modèle {model_name} téléchargé avec succès!"
            else:
                return False, f"❌ Erreur: {stderr}"
                
        except Exception as e:
            return False, f"❌ Exception: {str(e)}"
    
    def analyze_with_ollama(self, prompt: str, data_summary: Dict, model: str = "llama2") -> str:
        """Analyser avec Ollama local"""
        
        full_prompt = f"""
        Tu es un expert en analyse business pour parapharmacie avec 10 ans d'expérience.
        
        CONTEXTE DES DONNÉES:
        {json.dumps(data_summary, indent=2)}
        
        TÂCHE:
        {prompt}
        
        Fournis une analyse structurée avec:
        1. 📊 Insights clés basés sur les données
        2. 💡 Recommandations actionnables
        3. ⚠️ Risques identifiés
        4. 🚀 Opportunités de croissance
        5. 📈 KPIs recommandés
        
        Sois précis, utilise les chiffres fournis, et reste pratique.
        Réponse en français, format professionnel.
        """
        
        payload = {
            "model": model,
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "temperature": 0.7,
                "num_predict": 2000
            }
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=120  # Timeout plus long pour les modèles locaux
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("response", "Pas de réponse du modèle")
            else:
                return f"❌ Erreur Ollama: {response.status_code} - {response.text}"
                
        except Exception as e:
            return f"❌ Impossible de contacter Ollama: {str(e)}"

# Classe pour l'analyse des données
class PharmaDataAnalyzer:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.numeric_cols = []
        
    def preprocess_data(self):
        """Prétraiter les données"""
        self.df.columns = [str(col).strip() for col in self.df.columns]
        self.numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        return self.df
    
    def generate_data_summary(self) -> Dict:
        """Générer un résumé pour l'IA"""
        self.preprocess_data()
        
        # Identifier les colonnes
        product_cols = [col for col in self.df.columns if any(kw in str(col).lower() for kw in 
                         ['produit', 'product', 'nom', 'name', 'article'])]
        
        sales_cols = [col for col in self.df.columns if any(kw in str(col).lower() for kw in 
                      ['vente', 'sales', 'ca', 'revenue', 'chiffre'])]
        
        # Calculer les métriques
        total_sales = 0
        if sales_cols:
            for col in sales_cols:
                if col in self.df.columns and col in self.numeric_cols:
                    try:
                        total_sales += float(self.df[col].sum())
                    except:
                        pass
        
        # Top produits
        top_products = {}
        if product_cols and sales_cols:
            try:
                product_col = product_cols[0]
                sales_col = sales_cols[0]
                top_5 = self.df.groupby(product_col)[sales_col].sum().nlargest(5)
                top_products = {
                    'products': top_5.index.tolist(),
                    'values': top_5.values.tolist()
                }
            except:
                top_products = {}
        
        summary = {
            'dataset_info': {
                'lignes': len(self.df),
                'colonnes': len(self.df.columns),
                'types_colonnes': {col: str(dtype) for col, dtype in self.df.dtypes.items()}
            },
            'colonnes_identifiees': {
                'produits': product_cols[:3] if product_cols else ['Non identifié'],
                'ventes': sales_cols[:3] if sales_cols else ['Non identifié']
            },
            'metriques_business': {
                'ca_total': total_sales,
                'produits_uniques': len(product_cols),
                'moyenne_ventes': total_sales / len(self.df) if len(self.df) > 0 else 0,
                'top_5_produits': top_products
            },
            'qualite_donnees': {
                'valeurs_manquantes': int(self.df.isnull().sum().sum()),
                'pourcentage_complet': f"{((1 - self.df.isnull().sum().sum() / (len(self.df) * len(self.df.columns))) * 100):.1f}%"
            }
        }
        
        return summary

# Initialisation
if 'ollama_manager' not in st.session_state:
    st.session_state.ollama_manager = OllamaManager()
if 'analysis_data' not in st.session_state:
    st.session_state.analysis_data = None

# Sidebar
with st.sidebar:
    st.markdown('<div class="ollama-card">', unsafe_allow_html=True)
    st.markdown("### 🔧 Configuration Ollama")
    st.markdown('<span class="local-badge">100% LOCAL</span>', unsafe_allow_html=True)
    st.markdown('<span class="local-badge">100% GRATUIT</span>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Vérifier le statut Ollama
    status, message = st.session_state.ollama_manager.check_ollama_status()
    
    if status:
        st.success(message)
        
        # Sélection du modèle
        if st.session_state.ollama_manager.available_models:
            selected_model = st.selectbox(
                "Modèle IA local:",
                st.session_state.ollama_manager.available_models,
                index=0
            )
            st.session_state.ollama_manager.current_model = selected_model
        else:
            st.info("Aucun modèle détecté. Téléchargez-en un ci-dessous.")
    else:
        st.error(message)
        
        if st.button("🚀 Démarrer Ollama", use_container_width=True):
            with st.spinner("Démarrage d'Ollama..."):
                success, msg = st.session_state.ollama_manager.start_ollama_server()
                if success:
                    st.success(msg)
                    time.sleep(2)
                    st.rerun()
                else:
                    st.error(msg)
    
    st.markdown("---")
    
    # Télécharger des modèles
    st.markdown("### 📥 Télécharger un modèle")
    
    model_to_download = st.selectbox(
        "Choisir un modèle:",
        ["llama2:7b", "mistral:7b", "gemma:2b", "neural-chat:7b"],
        index=0
    )
    
    if st.button(f"📦 Télécharger {model_to_download}", use_container_width=True):
        with st.spinner(f"Téléchargement de {model_to_download}..."):
            success, msg = st.session_state.ollama_manager.pull_model(model_to_download)
            if success:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)
    
    st.markdown("---")
    st.markdown("### 💡 Conseils")
    st.info("""
    **Recommandations:**
    - **Llama2 7B:** Bon équilibre (3.8GB)
    - **Mistral 7B:** Très performant (4.1GB)  
    - **Gemma 2B:** Léger et rapide (1.6GB)
    
    **Espace disque nécessaire:**
    - Modèle 7B: ~4GB
    - Modèle 13B: ~8GB
    - Modèle 70B: ~40GB
    """)

# Zone principale
st.markdown("### 📁 Télécharger vos données Excel")

uploaded_file = st.file_uploader(
    "Déposez votre fichier de produits parapharmaceutiques",
    type=['xlsx', 'xls', 'csv'],
    help="Fichier Excel ou CSV contenant vos données produits"
)

if uploaded_file:
    # Charger les données
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        
        # Afficher les données
        with st.expander("👁️ Aperçu des données", expanded=True):
            st.dataframe(df.head(10), use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Lignes", len(df))
            with col2:
                st.metric("Colonnes", len(df.columns))
            with col3:
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                st.metric("Colonnes numériques", len(numeric_cols))
        
        # Préparer l'analyse
        analyzer = PharmaDataAnalyzer(df)
        data_summary = analyzer.generate_data_summary()
        st.session_state.analysis_data = data_summary
        
        # Afficher le résumé
        st.markdown("### 📋 Résumé des données")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Colonnes identifiées:**")
            for key, cols in data_summary['colonnes_identifiees'].items():
                st.write(f"• **{key}:** {', '.join(cols[:2])}")
        
        with col2:
            st.markdown("**Métriques:**")
            if data_summary['metriques_business']['ca_total'] > 0:
                st.write(f"• **CA Total:** {data_summary['metriques_business']['ca_total']:,.0f} €")
            st.write(f"• **Qualité données:** {data_summary['qualite_donnees']['pourcentage_complet']}")
        
        # Boutons d'analyse Ollama
        st.markdown("### 🧠 Analyses IA Locales")
        
        if not status:
            st.warning("⚠️ Ollama n'est pas démarré. Démarrez-le depuis la sidebar.")
        else:
            # Types d'analyse
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("📊 Analyse Business", use_container_width=True):
                    with st.spinner(f"Analyse avec {st.session_state.ollama_manager.current_model}..."):
                        prompt = """
                        Analyse les performances business de cette parapharmacie.
                        Identifie les forces, faiblesses, opportunités et menaces.
                        Donne des recommandations concrètes pour améliorer la rentabilité.
                        """
                        
                        response = st.session_state.ollama_manager.analyze_with_ollama(
                            prompt,
                            data_summary,
                            st.session_state.ollama_manager.current_model
                        )
                        
                        st.markdown(f'<div class="insight-card"><h4>📊 Analyse Business</h4>{response}</div>', unsafe_allow_html=True)
            
            with col2:
                if st.button("💰 Analyse Financière", use_container_width=True):
                    with st.spinner("Analyse financière en cours..."):
                        prompt = """
                        Analyse la santé financière de cette parapharmacie.
                        Calcule les marges potentielles, identifie les coûts cachés.
                        Recommande des optimisations de prix et de gestion des coûts.
                        """
                        
                        response = st.session_state.ollama_manager.analyze_with_ollama(
                            prompt,
                            data_summary,
                            st.session_state.ollama_manager.current_model
                        )
                        
                        st.markdown(f'<div class="insight-card"><h4>💰 Analyse Financière</h4>{response}</div>', unsafe_allow_html=True)
            
            with col3:
                if st.button("📦 Optimisation Stock", use_container_width=True):
                    with st.spinner("Analyse des stocks..."):
                        prompt = """
                        Analyse la gestion des stocks de cette parapharmacie.
                        Identifie les risques de rupture et les surstocks.
                        Recommande une politique de réapprovisionnement optimale.
                        """
                        
                        response = st.session_state.ollama_manager.analyze_with_ollama(
                            prompt,
                            data_summary,
                            st.session_state.ollama_manager.current_model
                        )
                        
                        st.markdown(f'<div class="insight-card"><h4>📦 Optimisation Stock</h4>{response}</div>', unsafe_allow_html=True)
            
            # Analyse personnalisée
            st.markdown("### 💡 Analyse Personnalisée")
            
            custom_prompt = st.text_area(
                "Posez votre question spécifique:",
                "Quels sont les produits les plus rentables et comment les promouvoir?",
                height=100
            )
            
            if st.button("🤖 Analyser avec IA Locale", type="primary", use_container_width=True):
                with st.spinner("L'IA locale analyse vos données..."):
                    response = st.session_state.ollama_manager.analyze_with_ollama(
                        custom_prompt,
                        data_summary,
                        st.session_state.ollama_manager.current_model
                    )
                    
                    st.markdown(f'<div class="insight-card"><h4>🤖 Réponse IA Locale</h4>{response}</div>', unsafe_allow_html=True)
            
            # Visualisations
            st.markdown("### 📈 Visualisations Automatiques")
            
            # Top produits
            if data_summary['metriques_business'].get('top_5_produits'):
                top_data = data_summary['metriques_business']['top_5_produits']
                if top_data.get('products') and top_data.get('values'):
                    fig = px.bar(
                        x=top_data['products'],
                        y=top_data['values'],
                        title="Top 5 Produits par Ventes",
                        labels={'x': 'Produit', 'y': 'Ventes'},
                        color=top_data['values'],
                        color_continuous_scale='Viridis'
                    )
                    st.plotly_chart(fig, use_container_width=True)
    
    except Exception as e:
        st.error(f"Erreur: {str(e)}")

else:
    # Page d'accueil
    st.markdown("""
    ## 🎯 Bienvenue dans l'Analyseur Pharma IA Local !
    
    ### **Pourquoi choisir cette solution ?**
    
    ✅ **100% Gratuit** - Pas d'API key, pas d'abonnement  
    ✅ **100% Local** - Vos données restent sur votre ordinateur  
    ✅ **100% Privé** - Aucune donnée envoyée sur internet  
    ✅ **Modèles Puissants** - Llama2, Mistral, Gemma  
    ✅ **Analyse Avancée** - Business, financière, stocks  
    
    ### **📋 Pré-requis:**
    
    1. **Espace disque:** 5-10GB libre
    2. **RAM:** 8GB minimum (16GB recommandé)
    3. **Ollama:** Installé (voir sidebar)
    4. **Modèle IA:** Téléchargé (voir sidebar)
    
    ### **⚡ Performance estimée:**
    
    | Modèle | Taille | RAM | Vitesse | Qualité |
    |--------|--------|-----|---------|---------|
    | Gemma 2B | 1.6GB | 4GB | ⚡⚡⚡⚡ | ⭐⭐⭐ |
    | Llama2 7B | 3.8GB | 8GB | ⚡⚡⚡ | ⭐⭐⭐⭐ |
    | Mistral 7B | 4.1GB | 8GB | ⚡⚡⚡ | ⭐⭐⭐⭐⭐ |
    | Llama2 13B | 7.3GB | 16GB | ⚡⚡ | ⭐⭐⭐⭐⭐ |
    
    ### **🚀 Pour commencer:**
    
    1. **Installez Ollama** (bouton dans la sidebar)
    2. **Téléchargez un modèle** (llama2:7b recommandé)
    3. **Uploader votre fichier Excel**
    4. **Lancez les analyses !**
    
    ---
    
    ### **💡 Exemple de fichier attendu:**
    
    | Produit | Catégorie | Prix | Quantité | CA | Stock |
    |---------|-----------|------|----------|----|-------|
    | Vitamine C | Complément | 15.99 | 100 | 1599 | 50 |
    | Paracétamol | Médicament | 3.50 | 200 | 700 | 100 |
    | Gel Douche | Hygiène | 8.99 | 150 | 1348.5 | 75 |
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p>💊 <strong>Pharma AI Analyzer v3.0</strong> | Powered by Ollama Local AI</p>
    <p style="font-size: 0.9rem;">100% Local • 100% Gratuit • 100% Privé</p>
    <p style="font-size: 0.8rem; margin-top: 1rem;">
    🔒 <strong>Sécurité:</strong> Vos données ne quittent jamais votre ordinateur
    </p>
</div>
""", unsafe_allow_html=True)