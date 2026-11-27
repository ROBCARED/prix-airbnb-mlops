# Prix Airbnb Paris : du modèle à l'API, avec une chaîne MLOps

Estimer le prix par nuit d'un logement Airbnb à Paris à partir de ses caractéristiques, et livrer ce modèle comme un vrai service : suivi des expériences, registre de modèles, API, tests, conteneur Docker et intégration continue.

Ce projet prolonge mon [tableau de bord Airbnb Paris](https://github.com/ROBCARED/AIRBNB) : le tableau de bord décrit le marché, ce projet prédit un prix.

## Résultats

46 493 annonces de location courte durée (30 nuits minimum au plus), prix médian 206 € par nuit. Évaluation sur 20 % des annonces mises de côté :

| Modèle | Erreur moyenne (MAE) | RMSE | R² | Erreur relative médiane |
|---|---|---|---|---|
| Référence : prix médian pour tous | 141,5 € | 230,8 € | −0,10 | 42,8 % |
| Ridge (régression linéaire) | 96,4 € | 511,0 € | −4,38 | 24,4 % |
| Forêt aléatoire | 76,9 € | 135,2 € | 0,62 | 21,2 % |
| **Gradient boosting (retenu)** | **73,4 €** | **129,8 €** | **0,65** | **20,3 %** |

Le modèle retenu divise par deux l'erreur de la référence. Pour la moitié des logements, l'estimation est à moins de 20 % du vrai prix.

## Ce que fait chaque brique

```
données Parquet ──► entraînement (scikit-learn) ──► MLflow : essais + registre
                                                      │
                                                      ▼
                     modele.joblib + fiche_modele.json ──► API FastAPI ──► image Docker
                                                      ▲
                            GitHub Actions : à chaque push, entraînement rapide + tests + image
```

| Brique | Fichier | Rôle |
|---|---|---|
| Préparation des données | `src/prix_airbnb/donnees.py` | Filtre la location courte durée, retire 1 % des prix extrêmes de chaque côté, garde seulement les informations connues avant de fixer un prix |
| Entraînement | `src/prix_airbnb/entrainement.py` | Compare 4 modèles dans un même pipeline scikit-learn (valeurs manquantes, mise à l'échelle, encodage des catégories), prix appris en logarithme |
| Suivi des expériences | MLflow (`mlflow.db`) | Chaque essai enregistre ses paramètres, ses métriques et le modèle ; le meilleur entre dans le registre sous le nom `prix-airbnb-paris`, avec un numéro de version |
| Service | `src/prix_airbnb/api.py` | API FastAPI : `/predire`, `/modele`, `/sante`, documentation interactive sur `/docs`, validation des entrées avec Pydantic |
| Tests | `tests/test_projet.py` | Pas de fuite de données, modèle meilleur que la référence, prédiction plausible, plus de voyageurs donne un prix plus élevé, entrée invalide refusée |
| Conteneur | `Dockerfile` | Deux étapes : l'image entraîne le modèle, puis une image de service légère sans MLflow, lancée sans droits administrateur |
| Intégration continue | `.github/workflows/ci.yml` | À chaque push : installation, entraînement rapide, tests, construction de l'image et appel réel de l'API dans le conteneur |

## Lancer le projet

```bash
make installer     # environnement Python et dépendances
make entrainer     # entraîne et compare les modèles (environ 1 minute)
make tests         # 7 tests
make mlflow        # interface MLflow sur http://localhost:5000
make api           # API sur http://localhost:8000/docs
make docker        # image Docker et API sur http://localhost:8000
```

Exemple d'appel :

```bash
curl -X POST http://localhost:8000/predire -H "Content-Type: application/json" \
  -d '{"latitude": 48.8606, "longitude": 2.3376, "accommodates": 4, "bedrooms": 2, "neighbourhood_cleansed": "Louvre"}'
```

## Ce que j'en retiens

- **Éviter la fuite de données.** Le jeu contient le revenu estimé, le taux d'occupation et le prix par chambre. Ils sont calculés à partir du prix : les donner au modèle lui ferait « connaître la réponse ». Ils sont exclus, et un test le vérifie.
- **Toujours comparer à une référence.** Un modèle n'a de valeur que s'il bat une règle simple ; ici, le prix médian de toutes les annonces.
- **Une bonne erreur médiane peut cacher de grosses erreurs.** La régression Ridge a une erreur médiane correcte (24 %) mais un R² très négatif : apprise en logarithme, elle produit quelques estimations énormes une fois revenue en euros. Regarder plusieurs métriques l'a montré.
- **Ce que le modèle ne sait pas.** Il ne voit ni les photos, ni la description, ni la saison : c'est pourquoi l'erreur reste autour de 20 %.

## Données

Annonces Airbnb de Paris, nettoyées dans le projet [AIRBNB](https://github.com/ROBCARED/AIRBNB) (`data/listings_clean.parquet`).

## Technologies

Python, pandas, scikit-learn, MLflow, FastAPI, Pydantic, pytest, Docker, GitHub Actions.
