"""Tests : données sans fuite, modèle meilleur que la référence, API fonctionnelle.

Ils supposent qu'un modèle a été entraîné (python -m prix_airbnb.entrainement --rapide).
"""
import json

import pytest
from fastapi.testclient import TestClient

from prix_airbnb import api, donnees

EXEMPLE = {
    "latitude": 48.8606, "longitude": 2.3376, "accommodates": 4, "bedrooms": 2, "beds": 2,
    "minimum_nights": 2, "number_of_reviews": 25, "review_scores_rating": 4.8,
    "host_listings_count": 1, "availability_365": 200, "room_type": "Entire home/apt",
    "property_type": "Entire rental unit", "neighbourhood_cleansed": "Louvre", "host_is_superhost": "t",
}


@pytest.fixture(scope="module")
def client():
    return TestClient(api.app)


def test_aucune_colonne_de_fuite():
    df = donnees.nettoyer(donnees.charger())
    assert not set(donnees.FUITES) & set(df.columns)
    assert df["minimum_nights"].max() <= 30
    assert df[donnees.CATEGORIELLES].isna().sum().sum() == 0


def test_modele_meilleur_que_la_reference():
    fiche = json.loads((api.DOSSIER / "fiche_modele.json").read_text(encoding="utf-8"))
    c = fiche["comparaison"]
    assert fiche["metriques_test"]["mae_euros"] < c["reference_mediane"]["mae_euros"]


def test_sante(client):
    assert client.get("/sante").json()["statut"] == "ok"


def test_prediction_plausible(client):
    r = client.post("/predire", json=EXEMPLE)
    assert r.status_code == 200
    assert 30 < r.json()["prix_estime_euros"] < 1500


def test_plus_de_voyageurs_plus_cher(client):
    petit = client.post("/predire", json={**EXEMPLE, "accommodates": 2, "bedrooms": 1, "beds": 1}).json()
    grand = client.post("/predire", json={**EXEMPLE, "accommodates": 8, "bedrooms": 4, "beds": 4}).json()
    assert grand["prix_estime_euros"] > petit["prix_estime_euros"]


def test_entree_invalide_refusee(client):
    r = client.post("/predire", json={**EXEMPLE, "latitude": 45.0})
    assert r.status_code == 422


def test_quartier_inconnu_accepte(client):
    r = client.post("/predire", json={**EXEMPLE, "neighbourhood_cleansed": "Quartier imaginaire"})
    assert r.status_code == 200
