import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def plot_data_and_predictions(data: pd.DataFrame, future_x: np.ndarray, future_y: np.ndarray) -> plt.Figure:
    """
    Crée un graphique des données historiques et des prévisions.

    Args:
        data (pd.DataFrame): Données avec colonnes 'Temps' et 'Valeur'.
        future_x (np.ndarray): Temps futurs pour les prévisions.
        future_y (np.ndarray): Valeurs prédites.

    Returns:
        plt.Figure: Figure Matplotlib.
    """
    # Configurer le style pour un look professionnel
    sns.set_style("whitegrid")
    plt.style.use('seaborn-v0_8')  # Style moderne
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(data['Temps'], data['Valeur'], label='Données historiques', marker='o', color='#1f77b4', linewidth=2)
    ax.plot(future_x, future_y, label='Prévisions', linestyle='--', color='#ff7f0e', linewidth=2)
    ax.set_xlabel("Temps", fontsize=12)
    ax.set_ylabel("Valeur", fontsize=12)
    ax.set_title("Prévisions Statistiques en Temps Réel", fontsize=14, pad=10)
    ax.legend(fontsize=10)
    plt.tight_layout()
    return fig