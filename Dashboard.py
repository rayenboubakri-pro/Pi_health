import streamlit as st
import pandas as pd
import os
from io import BytesIO
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuration de la page
st.set_page_config(
    page_title="Dashboard Parapharmacie",
    page_icon="💊",
    layout="wide"
)

# Style CSS personnalisé
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E86AB;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #2E86AB, #A23B72);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .section-header {
        color: #2E86AB;
        border-bottom: 2px solid #2E86AB;
        padding-bottom: 0.5rem;
        margin-top: 2rem;
    }
    .upload-box {
        border: 2px dashed #2E86AB;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        background-color: #f8f9fa;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .stButton>button {
        background-color: #2E86AB;
        color: white;
        border: none;
        padding: 0.5rem 2rem;
        border-radius: 5px;
    }
    .stButton>button:hover {
        background-color: #1c6b8c;
    }
</style>
""", unsafe_allow_html=True)

# Titre principal
st.markdown('<h1 class="main-header">📊 Dashboard Parapharmacie - Fusion Excel</h1>', unsafe_allow_html=True)

# Sidebar pour la navigation
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3067/3067256.png", width=100)
    st.markdown("## 📋 Menu")
    menu_option = st.radio(
        "Navigation",
        ["🏠 Accueil", "📁 Fusion Fichiers Excel", "📊 Analyse Données", "⚙️ Paramètres"]
    )
    
    st.markdown("---")
    st.markdown("### 📊 Statistiques")
    st.markdown("""
    - **Fichiers traités:** 0
    - **Dernière fusion:** --
    - **Version:** 1.0.0
    """)
    
    st.markdown("---")
    st.markdown("### 📅 Date")
    st.write(datetime.now().strftime("%d/%m/%Y %H:%M"))

# Section Accueil
if menu_option == "🏠 Accueil":
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("📈 Chiffre d'Affaires", "25 430 €", "+12%")
    with col2:
        st.metric("📦 Produits Vendus", "1 245", "+8%")
    with col3:
        st.metric("👥 Clients", "342", "+5%")
    
    st.markdown('<h2 class="section-header">🎯 Fonctionnalités Principales</h2>', unsafe_allow_html=True)
    
    features = [
        {"icon": "📁", "title": "Fusion Excel", "desc": "Combinez plusieurs fichiers Excel en un seul"},
        {"icon": "📊", "title": "Analyse Avancée", "desc": "Visualisez et analysez vos données"},
        {"icon": "🔧", "title": "Nettoyage", "desc": "Nettoyage automatique des données"},
        {"icon": "📈", "title": "Rapports", "desc": "Générez des rapports automatiques"}
    ]
    
    cols = st.columns(4)
    for idx, feature in enumerate(features):
        with cols[idx]:
            st.markdown(f"""
            <div style='text-align: center; padding: 1rem; border-radius: 10px; background: #f8f9fa;'>
                <div style='font-size: 2.5rem;'>{feature['icon']}</div>
                <h4>{feature['title']}</h4>
                <p>{feature['desc']}</p>
            </div>
            """, unsafe_allow_html=True)

# Section Fusion de fichiers Excel
elif menu_option == "📁 Fusion Fichiers Excel":
    st.markdown('<h2 class="section-header">📁 Fusion de Fichiers Excel</h2>', unsafe_allow_html=True)
    
    # Upload multiple de fichiers
    st.markdown('<div class="upload-box">', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "📤 Déposez vos fichiers Excel ici",
        type=['xlsx', 'xls', 'csv'],
        accept_multiple_files=True,
        help="Sélectionnez plusieurs fichiers Excel à fusionner"
    )
    st.markdown('</div>', unsafe_allow_html=True)
    
    if uploaded_files:
        # Afficher les fichiers uploadés
        st.markdown("### 📋 Fichiers sélectionnés")
        file_info = []
        for file in uploaded_files:
            file_info.append({
                "Nom": file.name,
                "Taille": f"{len(file.getvalue()) / 1024:.1f} KB",
                "Type": file.type
            })
        
        df_files = pd.DataFrame(file_info)
        st.dataframe(df_files, use_container_width=True)
        
        # Options de fusion
        st.markdown("### ⚙️ Options de fusion")
        col1, col2 = st.columns(2)
        
        with col1:
            merge_method = st.radio(
                "Méthode de fusion",
                ["Concaténation (empilement)", "Jointure (merge)"],
                help="Concaténation: empile les données, Jointure: fusionne sur une colonne commune"
            )
            
            if merge_method == "Jointure (merge)":
                merge_on = st.text_input("Colonne de jointure", value="ID")
        
        with col2:
            keep_headers = st.checkbox("Garder les en-têtes", value=True)
            reset_index = st.checkbox("Réinitialiser l'index", value=True)
            remove_duplicates = st.checkbox("Supprimer les doublons", value=True)
        
        # Bouton de fusion
        if st.button("🔄 Fusionner les fichiers", type="primary"):
            if len(uploaded_files) > 0:
                try:
                    dataframes = []
                    with st.spinner("Fusion en cours..."):
                        for file in uploaded_files:
                            # Lire le fichier Excel
                            if file.name.endswith('.csv'):
                                df = pd.read_csv(file)
                            else:
                                df = pd.read_excel(file)
                            dataframes.append(df)
                        
                        # Fusionner les dataframes
                        if merge_method == "Concaténation (empilement)":
                            merged_df = pd.concat(dataframes, ignore_index=reset_index)
                        else:
                            merged_df = dataframes[0]
                            for df in dataframes[1:]:
                                merged_df = pd.merge(merged_df, df, on=merge_on, how='outer')
                        
                        # Appliquer les options
                        if reset_index:
                            merged_df.reset_index(drop=True, inplace=True)
                        
                        if remove_duplicates:
                            merged_df.drop_duplicates(inplace=True)
                        
                        st.markdown('<div class="success-box">✅ Fusion réussie !</div>', unsafe_allow_html=True)
                        
                        # Afficher un aperçu
                        st.markdown("### 👁️ Aperçu des données fusionnées")
                        st.dataframe(merged_df.head(20), use_container_width=True)
                        
                        # Statistiques
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Nombre de lignes", merged_df.shape[0])
                        with col2:
                            st.metric("Nombre de colonnes", merged_df.shape[1])
                        with col3:
                            st.metric("Fichiers fusionnés", len(uploaded_files))
                        
                        # Téléchargement du fichier fusionné
                        st.markdown("### 💾 Télécharger le fichier fusionné")
                        
                        # Options de format
                        download_format = st.radio(
                            "Format de téléchargement",
                            ["Excel (.xlsx)", "CSV (.csv)"]
                        )
                        
                        # Préparer le fichier pour le téléchargement
                        buffer = BytesIO()
                        if download_format == "Excel (.xlsx)":
                            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                                merged_df.to_excel(writer, index=False, sheet_name='Données_Fusionnées')
                            filename = f"fusion_parapharmacie_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
                            mime_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        else:
                            merged_df.to_csv(buffer, index=False)
                            filename = f"fusion_parapharmacie_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                            mime_type = "text/csv"
                        
                        buffer.seek(0)
                        
                        st.download_button(
                            label=f"📥 Télécharger {download_format}",
                            data=buffer,
                            file_name=filename,
                            mime=mime_type,
                            type="primary"
                        )
                        
                except Exception as e:
                    st.error(f"Erreur lors de la fusion: {str(e)}")
            else:
                st.warning("Veuillez sélectionner au moins un fichier Excel.")
    else:
        st.info("📁 Veuillez sélectionner des fichiers Excel à fusionner")

# Section Analyse des données
elif menu_option == "📊 Analyse Données":
    st.markdown('<h2 class="section-header">📊 Analyse des Données</h2>', unsafe_allow_html=True)
    
    # Upload d'un fichier pour analyse
    analysis_file = st.file_uploader(
        "📤 Déposez un fichier Excel pour analyse",
        type=['xlsx', 'xls', 'csv'],
        key="analysis_upload"
    )
    
    if analysis_file:
        try:
            # Lire le fichier
            if analysis_file.name.endswith('.csv'):
                df_analysis = pd.read_csv(analysis_file)
            else:
                df_analysis = pd.read_excel(analysis_file)
            
            # Afficher les informations de base
            st.markdown("### 📋 Informations du dataset")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Lignes", df_analysis.shape[0])
            with col2:
                st.metric("Colonnes", df_analysis.shape[1])
            with col3:
                st.metric("Valeurs manquantes", df_analysis.isnull().sum().sum())
            with col4:
                st.metric("Doublons", df_analysis.duplicated().sum())
            
            # Statistiques descriptives
            st.markdown("### 📈 Statistiques descriptives")
            st.dataframe(df_analysis.describe(), use_container_width=True)
            
            # Visualisation
            st.markdown("### 📊 Visualisation")
            
            tab1, tab2, tab3 = st.tabs(["Colonnes numériques", "Valeurs manquantes", "Types de données"])
            
            with tab1:
                numeric_cols = df_analysis.select_dtypes(include=['number']).columns
                if len(numeric_cols) > 0:
                    selected_col = st.selectbox("Sélectionnez une colonne numérique", numeric_cols)
                    if selected_col:
                        st.bar_chart(df_analysis[selected_col].value_counts())
            
            with tab2:
                missing_data = df_analysis.isnull().sum()
                missing_df = pd.DataFrame({
                    'Colonne': missing_data.index,
                    'Valeurs manquantes': missing_data.values,
                    'Pourcentage': (missing_data.values / len(df_analysis)) * 100
                })
                st.dataframe(missing_df, use_container_width=True)
            
            with tab3:
                dtype_df = pd.DataFrame({
                    'Colonne': df_analysis.columns,
                    'Type': df_analysis.dtypes.values
                })
                st.dataframe(dtype_df, use_container_width=True)
                
        except Exception as e:
            st.error(f"Erreur lors de l'analyse: {str(e)}")

# Section Paramètres
elif menu_option == "⚙️ Paramètres":
    st.markdown('<h2 class="section-header">⚙️ Paramètres</h2>', unsafe_allow_html=True)
    
    st.markdown("### 🔧 Configuration de la fusion")
    
    with st.form("settings_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            default_format = st.selectbox(
                "Format par défaut",
                ["Excel (.xlsx)", "CSV (.csv)"]
            )
            auto_clean = st.checkbox("Nettoyage automatique", value=True)
        
        with col2:
            encoding = st.selectbox(
                "Encodage par défaut",
                ["UTF-8", "ISO-8859-1", "Windows-1252"]
            )
            max_file_size = st.number_input(
                "Taille max fichier (MB)",
                min_value=1,
                max_value=100,
                value=50
            )
        
        save_settings = st.form_submit_button("💾 Sauvegarder les paramètres")
        
        if save_settings:
            st.success("✅ Paramètres sauvegardés avec succès!")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>Dashboard Parapharmacie v1.0.0 • © 2024 • Outil de fusion Excel</p>
    </div>
    """,
    unsafe_allow_html=True
)