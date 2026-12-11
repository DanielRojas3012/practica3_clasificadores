# Declaración de uso de IA generativa

Herramienta: Claude (Anthropic), modelo Claude Opus 5.5, entre el 2 y el 11 de diciembre de 2026.

Hice la práctica de forma individual y usé IA como apoyo para entender el enunciado, programar los clasificadores propios (Distancia Mínima, 1-NN y K-NN en `src/clasificadores.py`) y el generador del dataset sintético (`src/datos.py`), y para hacer las pruebas, el notebook con los experimentos, las figuras y el borrador del reporte. También la usé para revisar la práctica contra el enunciado antes de entregarla. La declaro porque la práctica pide identificar toda la asistencia de IA generativa.

Lo que hice yo: revisé el código y los resultados hasta poder explicarlos, corrí las 12 pruebas, que comparan los clasificadores propios contra `NearestCentroid` y `KNeighborsClassifier` de scikit-learn y pasan todas, ejecuté el notebook con la semilla 42 y verifiqué que las cifras del reporte coincidieran con las tablas de `resultados/`.

Errores del modelo que se detectaron: algunas cifras de las conclusiones no coincidían con los resultados reales del notebook y se corrigieron.
