"""API de prédiction du prix par nuit.

Lancer en local :
    uvicorn prix_airbnb.api:app --reload
Documentation interactive : http://localhost:8000/docs
"""
import json
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

DOSSIER = Path(os.environ.get("DOSSIER_MODELES", Path(__file__).resolve().parents[2] / "modeles"))

app = FastAPI(
    title="Prix Airbnb Paris",
    description="Estime le prix par nuit d'un logement Airbnb à Paris à partir de ses caractéristiques.",
    version="1.0.0",
)
_modele = None
_fiche: dict = {}


def charger_modele():
    global _modele, _fiche
    if _modele is None:
        fichier = DOSSIER / "modele.joblib"
        if not fichier.exists():
            raise HTTPException(503, "Aucun modèle entraîné : lancez « python -m prix_airbnb.entrainement ».")
        _modele = joblib.load(fichier)
        _fiche = json.loads((DOSSIER / "fiche_modele.json").read_text(encoding="utf-8"))
    return _modele


class Logement(BaseModel):
    """Caractéristiques d'une annonce. Les champs facultatifs peuvent être omis."""
    latitude: float = Field(..., ge=48.80, le=48.91, examples=[48.8606])
    longitude: float = Field(..., ge=2.22, le=2.47, examples=[2.3376])
    accommodates: int = Field(..., ge=1, le=16, description="nombre de voyageurs", examples=[4])
    bedrooms: float | None = Field(None, ge=0, le=10, examples=[2])
    beds: float | None = Field(None, ge=0, le=20, examples=[2])
    minimum_nights: int = Field(2, ge=1, le=30, examples=[2])
    number_of_reviews: int = Field(0, ge=0, examples=[25])
    review_scores_rating: float | None = Field(None, ge=0, le=5, examples=[4.8])
    host_listings_count: float | None = Field(1, ge=0, examples=[1])
    availability_365: int = Field(180, ge=0, le=365, examples=[200])
    room_type: Literal["Entire home/apt", "Private room", "Hotel room", "Shared room"] = "Entire home/apt"
    property_type: str = Field("Entire rental unit", examples=["Entire rental unit"])
    neighbourhood_cleansed: str = Field(..., description="quartier, ex. Louvre, Panthéon, Buttes-Montmartre", examples=["Louvre"])
    host_is_superhost: Literal["t", "f"] = "f"


class Estimation(BaseModel):
    prix_estime_euros: float
    erreur_moyenne_du_modele_euros: float
    modele: str
    version: int


@app.get("/sante", summary="Vérifier que l'API répond")
def sante():
    return {"statut": "ok", "modele_charge": _modele is not None}


@app.get("/modele", summary="Informations sur le modèle en service")
def modele():
    charger_modele()
    return {k: _fiche[k] for k in ("modele", "version_registre", "entraine_le", "metriques_test", "variables")}


@app.post("/predire", response_model=Estimation, summary="Estimer le prix par nuit d'un logement")
def predire(logement: Logement):
    m = charger_modele()
    ligne = pd.DataFrame([logement.model_dump()])
    for c in ("latitude", "longitude", "accommodates", "bedrooms", "beds", "minimum_nights",
              "number_of_reviews", "review_scores_rating", "host_listings_count", "availability_365"):
        ligne[c] = ligne[c].astype(float)
    prix = float(m.predict(ligne[_fiche["variables"]])[0])
    return Estimation(
        prix_estime_euros=round(prix, 2),
        erreur_moyenne_du_modele_euros=round(_fiche["metriques_test"]["mae_euros"], 2),
        modele=_fiche["modele"],
        version=_fiche["version_registre"],
    )
