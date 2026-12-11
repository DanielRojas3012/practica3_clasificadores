# Práctica 3: comparativa de clasificadores

Práctica 3 de Inteligencia Artificial (ESCOM-IPN). Comparo seis clasificadores en dos datasets: Distancia Mínima, 1-NN y K-NN (programados desde cero con NumPy) contra Naïve Bayes, SVM y un Perceptrón Multicapa de scikit-learn. Uso un dataset sintético con ruido que generé yo y el dataset Wine de la UCI.

El reporte completo está en `Practica3_Clasificadores.docx`.

## Qué hay en cada carpeta

```
practica3_clasificadores/
├── src/
│   ├── clasificadores.py   # Distancia Mínima y K-NN (1-NN es K-NN con k = 1)
│   └── datos.py            # generador del dataset sintético y carga de Wine
├── tests/
│   └── test_clasificadores.py   # 12 pruebas: ejemplos a mano y comparación contra scikit-learn
├── notebooks/
│   └── Practica3_Clasificadores.ipynb   # todos los experimentos, ya ejecutado
├── figuras/            # gráficas que genera el notebook
├── resultados/         # tablas CSV y resumen.json
├── requirements.txt
└── ai_log.md           # declaración de uso de IA
```

## Instalación

Se necesita Python 3.10 o más nuevo.

```bash
python -m venv venv
venv\Scripts\activate          # en Windows
# source venv/bin/activate     # en Linux o Mac
pip install -r requirements.txt
```

## Cómo correrlo

Primero las pruebas, para ver que los clasificadores propios funcionan:

```bash
pytest
```

Luego el notebook completo:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Practica3_Clasificadores.ipynb
```

Tarda unos 7 minutos; casi todo es la validación cruzada anidada del final. Wine viene incluido en scikit-learn, así que no hay que descargar nada. Todo usa la semilla 42.

## Datasets

| Dataset | Muestras | Rasgos | Clases | Notas |
|---|---|---|---|---|
| Sintético | 600 | 4 | 3 | 2 rasgos útiles con clases que se traslapan, 2 rasgos de puro ruido, 5 % de etiquetas volteadas y 2 % de outliers |
| Wine (UCI) | 178 | 13 | 3 | Análisis químico de vinos de tres cultivares |
