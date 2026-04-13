import streamlit as st
import pandas as pd
import pyodbc

# Configuration de la page
st.set_page_config(page_title="DW_PI Viewer", layout="wide")

st.title("📊 DW_PI Database Viewer")
st.markdown("---")

# Liste des tables (directe, sans requête SQL)
TABLES = [
    "DIM_DATE", 
    "DimClients", 
    "DimDocuments", 
    "DimDocumentTypes",
    "DimFournisseur", 
    "DimPaymentModes", 
    "DimProductBrands",
    "DimProductCategories", 
    "DimProducts", 
    "Fact_Achat",
    "Fact_Competitive", 
    "fact_early_signal", 
    "Fact_Finance",
    "Fact_Vente", 
    "Produit_Concurrentiel", 
    "SephoraProducts"
]

# Fonction pour charger les données
def charger_table(nom_table, nombre_lignes):
    """Charge les données d'une table"""
    
    # Chaîne de connexion
    conn_str = (
        "DRIVER={ODBC Driver 17 for SQL Server};"
        "SERVER=RAYEN_BOUBAKRI,1433;"
        "DATABASE=DW_PI;"
        "UID=talend;"
        "PWD=talend;"
        "Encrypt=no;"
        "TrustServerCertificate=yes;"
    )
    
    try:
        # Connexion
        conn = pyodbc.connect(conn_str)
        
        # Requête
        query = f"SELECT TOP {nombre_lignes} * FROM {nom_table}"
        
        # Lecture des données
        df = pd.read_sql(query, conn)
        
        # Fermeture
        conn.close()
        
        return df, None
        
    except Exception as e:
        return None, str(e)

# Sidebar
with st.sidebar:
    st.header("🔍 Navigation")
    
    # Sélection de la table
    table_selectionnee = st.selectbox(
        "📋 Choisir une table", 
        TABLES,
        help="Sélectionnez la table à visualiser"
    )
    
    # Nombre de lignes
    nbre_lignes = st.slider(
        "📏 Nombre de lignes à afficher", 
        min_value=10, 
        max_value=500, 
        value=100,
        step=10
    )
    
    st.markdown("---")
    
    # Bouton de chargement
    bouton_charger = st.button("🚀 CHARGER LA TABLE", type="primary", use_container_width=True)

# Affichage principal
if bouton_charger:
    st.header(f"📄 Table: {table_selectionnee}")
    
    # Chargement
    with st.spinner(f"Chargement de {table_selectionnee}..."):
        df, erreur = charger_table(table_selectionnee, nbre_lignes)
    
    if erreur:
        st.error(f"❌ Erreur: {erreur}")
        
        # Détails pour debug
        with st.expander("🔧 Détails techniques"):
            st.code(f"""
            Table: {table_selectionnee}
            Lignes: {nbre_lignes}
            Erreur: {erreur}
            """)
    
    elif df is not None and not df.empty:
        # Succès
        st.success(f"✅ {len(df)} lignes chargées avec succès!")
        
        # Métriques
        col1, col2, col3 = st.columns(3)
        col1.metric("📊 Lignes affichées", len(df))
        col2.metric("📋 Colonnes", len(df.columns))
        col3.metric("💾 Taille", f"{df.memory_usage(deep=True).sum() / 1024:.1f} KB")
        
        # Affichage du tableau
        st.markdown("### 📋 Données")
        st.dataframe(df, use_container_width=True, height=450)
        
        # Export CSV
        st.markdown("### 💾 Export")
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Télécharger en CSV",
            data=csv,
            file_name=f"{table_selectionnee}.csv",
            mime="text/csv",
            use_container_width=True
        )
        
        # Aperçu des colonnes
        with st.expander("ℹ️ Informations sur les colonnes"):
            col_info = pd.DataFrame({
                'Colonne': df.columns,
                'Type': df.dtypes.values,
                'Valeurs non-nulles': df.count().values,
                'Valeurs uniques': [df[col].nunique() for col in df.columns]
            })
            st.dataframe(col_info, use_container_width=True)
            
    else:
        st.warning(f"⚠️ La table {table_selectionnee} est vide")

else:
    # Message d'accueil
    st.info("👈 **Sélectionnez une table dans le menu de gauche et cliquez sur 'CHARGER LA TABLE'**")
    
    # Aperçu des tables disponibles
    with st.expander("📚 Tables disponibles"):
        for t in TABLES:
            st.write(f"- {t}")

# Footer
st.markdown("---")
st.caption("DW_PI Database Explorer | Connexion directe sans cache")