"""Chargement et préparation des données Airbnb Paris.

On ne garde que les informations connues AVANT de fixer le prix d'une annonce
(taille, emplacement, type de logement, profil de l'hôte...). Les colonnes calculées
à partir du prix ou des réservations (revenu estimé, taux d'occupation, prix par
chambre) sont exclues : les utiliser ferait « tricher » le modèle (fuite de données).
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RACINE = Path(__file__).resolve().parents[2]
FICHIER = RACINE / "data" / "listings_clean.parquet"

CIBLE = "price"
NUMERIQUES = [
    "latitude", "longitude", "accommodates", "bedrooms", "beds",
    "minimum_nights", "number_of_reviews", "review_scores_rating",
    "host_listings_count", "availability_365",
]
CATEGORIELLES = ["room_type", "property_type", "neighbourhood_cleansed", "host_is_superhost"]
VARIABLES = NUMERIQUES + CATEGORIELLES

# Colonnes interdites : elles dépendent du prix ou des réservations.
FUITES = ["estimated_revenue_l365d", "estimated_occupancy_l365d", "occupancy_rate_pct", "price_per_bedroom"]


def charger(fichier: Path = FICHIER) -> pd.DataFrame:
    return pd.read_parquet(fichier)


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Location courte durée (30 nuits minimum au plus) et prix hors valeurs extrêmes (1 % de chaque côté)."""
    df = df[df["minimum_nights"] <= 30]
    bas, haut = df[CIBLE].quantile([0.01, 0.99])
    df = df[df[CIBLE].between(bas, haut)].copy()
    df[NUMERIQUES] = df[NUMERIQUES].astype(float)  # des valeurs peuvent manquer en production
    for c in CATEGORIELLES:
        df[c] = df[c].astype("string").fillna("inconnu").astype(str)
    return df[VARIABLES + [CIBLE]].reset_index(drop=True)


def decouper(df: pd.DataFrame, taille_test: float = 0.2, graine: int = 42):
    X, y = df[VARIABLES], df[CIBLE].astype(float)
    return train_test_split(X, y, test_size=taille_test, random_state=graine)
