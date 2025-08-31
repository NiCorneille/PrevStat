import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

def generate_dummy_data(n_points: int = 10, trend_slope: float = 2.0, noise_level: float = 5.0) -> pd.DataFrame:
    """
    Génère des données simulées en temps réel avec une tendance linéaire et du bruit.

    Args:
        n_points (int): Nombre de points de données à générer.
        trend_slope (float): Pente de la tendance linéaire.
        noise_level (float): Écart-type du bruit gaussien.

    Returns:
        pd.DataFrame: DataFrame avec colonnes 'Temps' et 'Valeur'.
    """
    x = np.arange(n_points)
    y = trend_slope * x + np.random.normal(0, noise_level, n_points)
    return pd.DataFrame({'Temps': x, 'Valeur': y})

def make_prediction(data: pd.DataFrame, steps_ahead: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """
    Entraîne un modèle de régression linéaire et prédit les valeurs futures.

    Args:
        data (pd.DataFrame): Données avec colonnes 'Temps' et 'Valeur'.
        steps_ahead (int): Nombre de pas à prédire dans le futur.

    Returns:
        tuple[np.ndarray, np.ndarray]: Temps futurs et valeurs prédites.
    """
    X = data['Temps'].values.reshape(-1, 1)
    y = data['Valeur'].values
    model = LinearRegression()
    model.fit(X, y)
    future_x = np.arange(data['Temps'].max() + 1, data['Temps'].max() + steps_ahead + 1).reshape(-1, 1)
    future_y = model.predict(future_x)
    return future_x.flatten(), future_y