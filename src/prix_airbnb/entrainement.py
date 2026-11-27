"""Entraîne plusieurs modèles, les compare dans MLflow et garde le meilleur.

Usage :
    python -m prix_airbnb.entrainement            # entraînement complet
    python -m prix_airbnb.entrainement --rapide   # échantillon réduit (tests, CI)

Chaque essai est enregistré dans MLflow (paramètres, métriques, modèle).
Le meilleur modèle (plus petite erreur moyenne en euros) est :
  - enregistré dans le registre MLflow sous le nom « prix-airbnb-paris » ;
  - exporté dans modeles/modele.joblib avec sa fiche modeles/fiche_modele.json,
    que l'API charge au démarrage.
"""
import argparse
import json
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prix_airbnb import donnees

DOSSIER_MODELES = donnees.RACINE / "modeles"
NOM_REGISTRE = "prix-airbnb-paris"
TYPES_SURS = ["numpy.dtype", "sklearn.tree._tree.Tree",
              "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


def preparation() -> ColumnTransformer:
    num = Pipeline([("manquants", SimpleImputer(strategy="median")), ("echelle", StandardScaler())])
    cat = Pipeline([
        ("manquants", SimpleImputer(strategy="most_frequent")),
        ("encodage", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)),
    ])
    return ColumnTransformer([("num", num, donnees.NUMERIQUES), ("cat", cat, donnees.CATEGORIELLES)])


def candidats(rapide: bool) -> dict:
    """Les modèles comparés. Le prix est appris en logarithme (distribution très étalée)."""
    arbres = 60 if rapide else 300
    modeles = {
        "reference_mediane": DummyRegressor(strategy="median"),
        "ridge": Ridge(alpha=1.0),
        "foret_aleatoire": RandomForestRegressor(n_estimators=arbres, min_samples_leaf=3, n_jobs=-1, random_state=42),
        "gradient_boosting": HistGradientBoostingRegressor(max_iter=arbres, learning_rate=0.06, random_state=42),
    }
    return {
        nom: Pipeline([
            ("preparation", preparation()),
            ("modele", TransformedTargetRegressor(regressor=m, func=np.log1p, inverse_func=np.expm1)),
        ])
        for nom, m in modeles.items()
    }


def mesurer(y_vrai, y_pred) -> dict:
    erreur_rel = np.abs(y_pred - y_vrai) / y_vrai
    return {
        "mae_euros": float(mean_absolute_error(y_vrai, y_pred)),
        "rmse_euros": float(np.sqrt(mean_squared_error(y_vrai, y_pred))),
        "r2": float(r2_score(y_vrai, y_pred)),
        "erreur_relative_mediane": float(np.median(erreur_rel)),
    }


def entrainer(rapide: bool = False, suivi: str | None = None) -> dict:
    mlflow.set_tracking_uri(suivi or f"sqlite:///{donnees.RACINE / 'mlflow.db'}")
    mlflow.set_experiment("prix-airbnb-paris")

    df = donnees.nettoyer(donnees.charger())
    if rapide:
        df = df.sample(n=min(5000, len(df)), random_state=42)
    X_train, X_test, y_train, y_test = donnees.decouper(df)

    resultats = {}
    for nom, pipe in candidats(rapide).items():
        with mlflow.start_run(run_name=nom) as run:
            pipe.fit(X_train, y_train)
            m = mesurer(y_test.to_numpy(), pipe.predict(X_test))
            mlflow.log_params({"modele": nom, "lignes_entrainement": len(X_train), "lignes_test": len(X_test), "rapide": rapide})
            mlflow.log_metrics(m)
            # Types que nous avons créés nous-mêmes (encodeur, arbres) : sûrs à recharger.
            info = mlflow.sklearn.log_model(pipe, name="modele", input_example=X_test.head(3),
                                            skops_trusted_types=TYPES_SURS)
            resultats[nom] = {"metriques": m, "pipeline": pipe, "run_id": run.info.run_id, "model_uri": info.model_uri}
            print(f"{nom:<20} MAE {m['mae_euros']:7.1f} €   R² {m['r2']:.3f}   erreur médiane {m['erreur_relative_mediane']:.1%}")

    meilleur = min(resultats, key=lambda n: resultats[n]["metriques"]["mae_euros"])
    r = resultats[meilleur]
    version = mlflow.register_model(r["model_uri"], NOM_REGISTRE)

    DOSSIER_MODELES.mkdir(exist_ok=True)
    joblib.dump(r["pipeline"], DOSSIER_MODELES / "modele.joblib")
    fiche = {
        "modele": meilleur,
        "version_registre": int(version.version),
        "run_mlflow": r["run_id"],
        "entraine_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rapide": rapide,
        "metriques_test": r["metriques"],
        "comparaison": {n: v["metriques"] for n, v in resultats.items()},
        "variables": donnees.VARIABLES,
    }
    (DOSSIER_MODELES / "fiche_modele.json").write_text(json.dumps(fiche, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nMeilleur modèle : {meilleur} (version {version.version} dans le registre MLflow)")
    return fiche


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--rapide", action="store_true", help="échantillon de 5 000 annonces et moins d'arbres")
    entrainer(rapide=a.parse_args().rapide)
