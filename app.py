import streamlit as st
import pandas as pd
from models.prediction import generate_dummy_data, make_prediction
from utils.visualization import plot_data_and_predictions

# Configuration de la page pour un look professionnel
st.set_page_config(page_title="Prévision Statistique", layout="wide", page_icon="📈")

# CSS personnalisé pour améliorer l'apparence
st.markdown("""
    <style>
    .main {background-color: #f5f5f5;}
    .stButton>button {background-color: #1f77b4; color: white; border-radius: 5px;}
    .stSlider {background-color: #ffffff; padding: 10px; border-radius: 5px;}
    h1 {color: #1f77b4;}
    </style>
""", unsafe_allow_html=True)

# Titre et description
st.title("📈 Application de Prévision Statistique en Temps Réel")
st.markdown("""
    Cette application simule des données en temps réel et utilise une régression linéaire pour prédire les valeurs futures.
    Ajustez les paramètres ci-dessous pour personnaliser les prévisions.
""")

# Sidebar pour les paramètres
st.sidebar.header("Paramètres")
n_points = st.sidebar.slider("Nombre de points de données", 5, 50, 10, step=5)
steps_ahead = st.sidebar.slider("Période de prévision", 5, 20, 10, step=1)
noise_level = st.sidebar.slider("Niveau de bruit", 0.0, 10.0, 5.0, step=0.5)

# Initialiser les données dans l'état de la session
if 'data' not in st.session_state:
    st.session_state.data = generate_dummy_data(n_points=n_points, noise_level=noise_level)

# Bouton pour mettre à jour les données
if st.sidebar.button("Mettre à jour les données"):
    new_data = generate_dummy_data(n_points=n_points, noise_level=noise_level)
    st.session_state.data = pd.concat([st.session_state.data, new_data]).reset_index(drop=True)

# Mise en page avec colonnes
col1, col2 = st.columns([2, 1])

# Colonne 1 : Graphique
with col1:
    st.subheader("Graphique des Données et Prévisions")
    future_x, future_y = make_prediction(st.session_state.data, steps_ahead=steps_ahead)
    fig = plot_data_and_predictions(st.session_state.data, future_x, future_y)
    st.pyplot(fig)

# Colonne 2 : Données et prévisions
with col2:
    st.subheader("Données Actuelles")
    st.dataframe(st.session_state.data.tail(10), height=200)
    
    st.subheader("Prévisions")
    future_df = pd.DataFrame({'Temps': future_x, 'Valeur Prédite': future_y})
    st.dataframe(future_df, height=200)
    
    # Option d'exportation
    st.subheader("Exporter les données")
    csv = future_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Télécharger les prévisions (CSV)",
        data=csv,
        file_name="previsions.csv",
        mime="text/csv"
    )

# Footer
st.markdown("---")
st.markdown("**Développé avec Streamlit** | Données simulées pour démonstration")