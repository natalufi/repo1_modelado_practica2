# Practica 2 - Repo 1: Modelado

Notebook de modelado para deteccion de impago con optimizacion de hiperparametros, calibracion, incertidumbre y persistencia del modelo final.

## Estructura

```text
repo1_modelado/
├── artifacts/
│   ├── preprocessor.pkl
│   └── filter.pkl
├── data/
│   ├── df_train_small.csv
│   ├── df_train_balanced.csv
│   ├── df_test_small.csv
│   └── variables_withExperts.xlsx
├── models/
│   ├── practica2_model.pkl
│   └── feature_schema.json
├── src/
│   ├── preprocessing/
│   ├── filtering/
│   └── practica2_model.py
├── practica2_notebook_desde_cero.ipynb
├── pyproject.toml
└── uv.lock
```

`preprocessor.pkl` y `filter.pkl` son objetos ya fitteados de la Practica 1. El notebook los carga y usa solo sus metodos `transform`; no se vuelve a fittear el preprocesador ni el filtro.

## Instalacion

Desde la raiz del repo:

```bash
uv sync
```

## Ejecucion

```bash
uv run jupyter lab practica2_notebook_desde_cero.ipynb
```

Ejecutar el notebook completo con `Run All`. La configuracion de entrega usa `N_TRIALS = 30` y todos los datos (`N_ROWS_* = None`), por lo que puede tardar bastante porque el preprocesador contiene embeddings de texto.

Al final se generan:

```text
models/practica2_model.pkl
models/feature_schema.json
```

El modelo persistido implementa:

- `predict(X)`
- `predict_proba(X)`
- `predict_interval(X)`
- `decision(X)`

## Decisiones metodologicas

- Optuna minimiza `Log Loss`, una proper scoring rule que penaliza probabilidades mal ordenadas y mal calibradas.
- Se comparan LightGBM y XGBoost, cada uno con y sin tratamiento de desbalanceo.
- Se usa `TPESampler(multivariate=True)` y `HyperbandPruner`, cambiando el pruner usado en el notebook de referencia.
- Se amplia el espacio de busqueda con hiperparametros como `feature_fraction_bynode` en LightGBM y `min_child_weight` en XGBoost.
- La calibracion se decide con metricas, comparando ECE, Brier, Log Loss, AUC y MCC.
- La incertidumbre se mide mediante intervalo conformal sobre la probabilidad estimada, con cuantiles por bins de probabilidad para evitar intervalos globales excesivamente uniformes. Si la anchura del intervalo supera `0.2`, la prediccion se deriva a un agente.

## Reproducibilidad

Se fija `random_state = 42` en splits y modelos. Las dependencias quedan bloqueadas en `uv.lock` tras ejecutar `uv sync`.

## Resultados clave

- **Modelo ganador**: LightGBM sin balanceo (`lgbm_unbalanced`)
- **Log Loss en test**: 0.4678
- **ECE (calibración)**: 0.0309 (excelente, por debajo de 0.05)
- **ROC-AUC**: 0.6775
- **Derivación a agente**: 100% de los casos con umbral 0.2 (justificado por el bajo recall del modelo)

## Limitaciones y trabajo futuro

- El recall del modelo es bajo (~5%), lo que provoca que todos los casos se deriven a agente con el umbral actual
- Se podría ajustar el umbral de derivación o el alpha del intervalo conformal para reducir la tasa de derivación
- Mejora esperable con más datos y feature engineering adicional