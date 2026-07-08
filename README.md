# Data Mining: Regression, PCA, Clustering & Time Series Forecasting

*Proyecto de Data Mining con dos estudios de caso: predicción de salarios (regresión, PCA, análisis factorial, clustering, regresión logística) y predicción de series temporales (Holt, AR, ARIMA) sobre la cotización de Microsoft.*

---

## 🇪🇸 Español

### Descripción

Este proyecto aplica un conjunto amplio de técnicas de minería de datos sobre dos casos prácticos independientes:

1. **Análisis de salarios** — un dataset de perfiles profesionales (edad, experiencia, educación, puesto, país, raza, género y salario), sobre el que se realiza limpieza de datos, modelado predictivo y segmentación.
2. **Series temporales financieras** — la cotización diaria de Microsoft (2020 en adelante), sobre la que se evalúa estacionariedad y se comparan distintos modelos de forecasting.

### Notebook 1 — `01_regression_pca_clustering.ipynb`

| Bloque | Técnica |
|---|---|
| EDA | Análisis exploratorio, detección de cardinalidad y asimetría |
| Correlaciones | Pearson (numéricas) y V de Cramér (categóricas) |
| Valores nulos | Diagnóstico MAR e imputación por moda/media |
| Outliers | Detección por IQR y tratamiento por winsorización |
| Preparación de datos | One-hot encoding, recategorización de variables de alta cardinalidad, escalado |
| Regresión lineal | Modelo base, validación cruzada (K-Fold), Forward Selection |
| PCA | Varianza explicada, número óptimo de componentes, condition number |
| Análisis Factorial | Criterio de Kaiser, cargas factoriales, comunalidades, biplot |
| Regresión logística | Predicción de género, *odds ratios*, matriz de confusión, curva ROC-AUC |
| Clustering | Clustering jerárquico aglomerativo (Ward y Complete), perfilado de segmentos |

**Resultados destacados:**
- Regresión lineal: R² ≈ 0.80 en test, sin sobreajuste, con heterocedasticidad moderada en salarios altos.
- PCA: 46 componentes explican el 95% de la varianza (39 según criterio de Kaiser).
- Regresión logística: AUC ≈ 0.70, accuracy ≈ 65.5%.
- Clustering: 4 segmentos claramente diferenciados por antigüedad profesional (junior, intermedio, senior, muy senior).

### Notebook 2 — `02_time_series_forecasting.ipynb`

| Bloque | Técnica |
|---|---|
| Diagnóstico | Inspección visual, ACF/PACF, test de Dickey-Fuller (ADF) |
| Modelado | Suavizado exponencial de Holt (nivel + tendencia) |
| Modelado autorregresivo | AR(1) sobre serie diferenciada, diagnóstico de residuos (Ljung-Box, Jarque-Bera) |
| Modelado ARIMA | Búsqueda de orden óptimo (p,d,q) por AIC/BIC, evaluación con MAE/RMSE |

**Resultados destacados:**
- La serie no es estacionaria (ADF p-valor 0.58); estacionaria tras diferenciación de primer orden.
- El modelo ARIMA(1,1,3) obtiene el mejor ajuste frente a Holt y AR(1) simple, aunque suaviza la volatilidad de corto plazo, algo esperable en series financieras.

### Stack técnico

`Python` · `pandas` · `NumPy` · `scikit-learn` · `statsmodels` · `matplotlib` / `seaborn` · `scipy`

### Datos

Los datasets originales (`Salary_MD.csv`, `Microsoft_Stock.csv`) no se incluyen en el repositorio por tamaño/licencia. Colócalos en `data/` con esos nombres para reproducir el análisis.

### Cómo ejecutar

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

---

## 🇬🇧 English

### Overview

This project applies a broad set of data mining techniques across two independent case studies:

1. **Salary analysis** — a dataset of professional profiles (age, experience, education, job title, country, race, gender, and salary), covering data cleaning, predictive modeling, and segmentation.
2. **Financial time series** — Microsoft's daily stock closing price (2020 onward), covering stationarity testing and forecasting model comparison.

### Notebook 1 — `01_regression_pca_clustering.ipynb`

| Section | Technique |
|---|---|
| EDA | Exploratory analysis, cardinality and skewness detection |
| Correlation | Pearson (numerical) and Cramér's V (categorical) |
| Missing values | MAR diagnosis and mode/mean imputation |
| Outliers | IQR-based detection and winsorization |
| Data preparation | One-hot encoding, high-cardinality recategorization, scaling |
| Linear regression | Baseline model, K-Fold cross-validation, forward feature selection |
| PCA | Explained variance, optimal number of components, condition number |
| Factor Analysis | Kaiser criterion, factor loadings, communalities, biplot |
| Logistic regression | Gender prediction, odds ratios, confusion matrix, ROC-AUC |
| Clustering | Agglomerative hierarchical clustering (Ward and Complete linkage), segment profiling |

**Key results:**
- Linear regression: R² ≈ 0.80 on test, no overfitting, moderate heteroscedasticity at high salary ranges.
- PCA: 46 components explain 95% of variance (39 under the Kaiser criterion).
- Logistic regression: AUC ≈ 0.70, accuracy ≈ 65.5%.
- Clustering: 4 clearly differentiated segments by career stage (junior, mid-level, senior, executive).

### Notebook 2 — `02_time_series_forecasting.ipynb`

| Section | Technique |
|---|---|
| Diagnostics | Visual inspection, ACF/PACF, Augmented Dickey-Fuller (ADF) test |
| Modeling | Holt's exponential smoothing (level + trend) |
| Autoregressive modeling | AR(1) on differenced series, residual diagnostics (Ljung-Box, Jarque-Bera) |
| ARIMA modeling | Optimal order (p,d,q) search via AIC/BIC, evaluation via MAE/RMSE |

**Key results:**
- The series is non-stationary (ADF p-value 0.58); stationary after first-order differencing.
- ARIMA(1,1,3) achieves the best fit versus Holt and simple AR(1), though it smooths out short-term volatility — an expected limitation on financial series.

### Tech stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `statsmodels` · `matplotlib` / `seaborn` · `scipy`

### Data

Original datasets (`Salary_MD.csv`, `Microsoft_Stock.csv`) are not included due to size/license. Place them in `data/` with those names to reproduce the analysis.

### How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```
