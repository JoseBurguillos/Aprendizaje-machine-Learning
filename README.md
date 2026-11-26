# 🏠 Aprendizaje de machine learning: predicción del precio de viviendas

Proyecto de aprendizaje en el que practico **análisis de datos con pandas y NumPy** y entreno mi primer modelo de **regresión con scikit-learn** para predecir el precio de una vivienda.

## Qué hay en el repositorio

| Archivo | Qué hace |
|---|---|
| `viviendas.csv` | Dataset de 2.000 viviendas: ciudad, zona, metros, habitaciones, baños, antigüedad, planta, ascensor, terraza, parking, distancia al centro y precio. |
| `mi_practica_numpy_pandas.py` | Exploración del dataset: dimensiones, tipos de datos, estadísticas (máximo, mínimo, mediana, media) con pandas y con NumPy, y filtros. |
| `modelo_viviendas.py` | Modelo de **regresión lineal** que predice el precio. |

## Cómo funciona el modelo

1. Separa las columnas de entrada (numéricas y categóricas) y la columna objetivo (`precio`).
2. Divide los datos en **80 % entrenamiento y 20 % prueba**, de forma estratificada por ciudad para que todas estén representadas.
3. Convierte `ciudad` y `zona` en números con **OneHotEncoder** dentro de un `ColumnTransformer`.
4. Une el preprocesado y la `LinearRegression` en un **Pipeline**.
5. Evalúa con **MAE, RMSE y R²** sobre viviendas que el modelo no ha visto.

## Cómo ejecutarlo

```bash
pip install pandas numpy scikit-learn
python mi_practica_numpy_pandas.py
python modelo_viviendas.py
```

## Lo que he aprendido

- Diferencia entre datos de entrenamiento y de prueba, y por qué se evalúa con datos no vistos.
- Cómo tratar columnas de texto (one-hot encoding) para que un modelo pueda usarlas.
- Qué significan MAE, RMSE y R² y cómo interpretarlos.

Lo aplico después en el [Asistente de compra de vehículos](https://github.com/JoseBurguillos/Asistente-de-compra-de-vehiculos), con un dataset real y un Random Forest.

`Python` `pandas` `NumPy` `scikit-learn`
