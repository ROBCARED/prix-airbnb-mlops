# Étape 1 : entraînement du modèle dans l'image (reproductible, sans dépendre du poste local)
FROM python:3.15-slim AS entrainement
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY data/ data/
COPY src/ src/
ENV PYTHONPATH=/app/src
RUN python -m prix_airbnb.entrainement

# Étape 2 : image de service légère, sans MLflow ni outils d'entraînement
FROM python:3.15-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src/ src/
COPY --from=entrainement /app/modeles/ modeles/
ENV PYTHONPATH=/app/src
RUN useradd --create-home api && chown -R api /app
USER api
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/sante')"
CMD ["uvicorn", "prix_airbnb.api:app", "--host", "0.0.0.0", "--port", "8000"]
