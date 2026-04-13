

import streamlit as st

# ===== CONFIG =====
st.set_page_config(
    page_title="Parapharmacie Dashboard",
    page_icon="📊",
    layout="wide"
)

# ===== HEADER =====
st.markdown("""
    <div style='background: linear-gradient(90deg, #1F618D, #27AE60);
                padding: 25px;
                border-radius: 12px;
                text-align: center;
                box-shadow: 0px 4px 10px rgba(0,0,0,0.2);'>
        <h1 style='color:white;'>📊 Dashboard Parapharmacie</h1>
        <p style='color:white; font-size:18px;'>Analyse intelligente & visualisation des données</p>
    </div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ===== SIDEBAR =====
st.sidebar.title("🔎 Navigation")
menu = st.sidebar.radio("Aller à :", ["📊 Dashboard", "📌 Infos", "📞 Contact"])

# ===== DASHBOARD =====
if menu == "📊 Dashboard":

    st.markdown("### 📈 Visualisation en temps réel")

    st.info("⚠️ Assurez-vous d'être connecté à Power BI sinon le dashboard peut ne pas s'afficher (RLS activé).")

    powerbi_iframe = """
    <iframe title="paraPHARMANOURSINEcomplete" width="1140" height="541.25" src="https://app.powerbi.com/reportEmbed?reportId=4b76eb3f-21f7-423a-b3b1-eaa48a61cbc5&autoAuth=true&ctid=604f1a96-cbe8-43f8-abbf-f8eaf5d85730" frameborder="0" allowFullScreen="true"></iframe>
    """

    st.components.v1.html(powerbi_iframe, height=750)

# ===== INFOS =====
elif menu == "📌 Infos":

    st.markdown("""
    ## 📌 À propos du projet
    
    Ce dashboard interactif permet :
    
    - 📊 Analyse des ventes en parapharmacie  
    - 🧾 Suivi des produits et catégories  
    - 📈 Visualisation des KPI (indicateurs clés)  
    - 🔍 Exploration des données en temps réel  
    
    ---
    
    ### 🔧 Technologies utilisées
    - Streamlit (interface web)
    - Power BI (visualisation)
    - Data Analytics
    
    ---
    
    🎯 Objectif : Aider à la prise de décision grâce à la data
    """)

# ===== CONTACT =====
elif menu == "📞 Contact":

    st.markdown("""
    ## 📞 Contact
    
    👨‍💻 Réalisé par : **Rayen Boubakri**  
    🎓 École : ESPRIT  
    📧 Email : rayen@example.com  
    
    ---
    
    💼 Projet académique en Data Visualisation
    """)

# ===== FOOTER =====
st.markdown("""
<hr style="margin-top:40px;">
<center style="color:gray;">
🚀 Projet Data Visualisation | Streamlit + Power BI  
</center>
""", unsafe_allow_html=True)