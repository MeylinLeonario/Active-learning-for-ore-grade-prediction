# Active Learning

## ¿Qué es Active Learning?

El **Active Learning (AL)** es una rama del Machine Learning cuyo objetivo es **reducir la cantidad de datos etiquetados necesarios para entrenar un modelo sin perder rendimiento**.

La idea central es extremadamente simple:

> En lugar de etiquetar todos los datos disponibles, dejamos que el modelo decida cuáles ejemplos son los más valiosos para aprender.

Esto es especialmente útil cuando obtener la etiqueta verdadera es costoso.

Por ejemplo:

- Un médico debe revisar una radiografía.
- Un geólogo debe analizar una muestra mineral.
- Un experto debe inspeccionar imágenes satelitales.
- Un investigador debe medir experimentalmente una propiedad física.

En todos esos casos, el tiempo humano tiene un costo elevado.

---

# El problema del aprendizaje supervisado tradicional

Supongamos que tenemos un conjunto de datos

\[
D = \{(x_i,y_i)\}_{i=1}^{N}
\]

donde

- \(x_i\) representa las características (features)
- \(y_i\) representa la etiqueta (label)

En aprendizaje supervisado clásico entrenamos utilizando todos los pares.

```
Todos los datos
        │
        ▼
 Entrenamiento
        │
        ▼
     Modelo final
```

El problema es que obtener todas las etiquetas puede ser extremadamente caro.

---

# La idea fundamental

En Active Learning se divide el conjunto de datos en dos partes.

## Conjunto etiquetado

\[
L
\]

Contiene ejemplos cuya respuesta ya conocemos.

```
(x1,y1)
(x2,y2)
(x3,y3)
```

---

## Conjunto no etiquetado

\[
U
\]

Contiene únicamente las características.

```
x4
x5
x6
x7
x8
```

El algoritmo puede consultar únicamente algunos de esos ejemplos.

---

# Ciclo iterativo

El procedimiento general es:

```
Inicializar conjunto etiquetado
            │
            ▼
Entrenar un modelo provisional
            │
            ▼
Evaluar datos sin etiqueta
            │
            ▼
Elegir el más informativo
            │
            ▼
Solicitar etiqueta real
            │
            ▼
Agregar al conjunto etiquetado
            │
            ▼
Repetir
```

Cada iteración mejora el modelo utilizando la menor cantidad posible de ejemplos nuevos.

---

# ¿Por qué funciona?

No todos los datos contienen la misma cantidad de información.

Imaginemos un clasificador entre perros y gatos.

```
Perro claro      → aporta poco
Gato claro       → aporta poco

Animal borroso
que parece ambos → aporta mucho
```

Los ejemplos ambiguos ayudan más a definir la frontera de decisión.

Por ello Active Learning intenta encontrar justamente esos ejemplos.

---

# Objetivo matemático

Sea

\[
f_\theta(x)
\]

un modelo parametrizado por \(\theta\).

Queremos minimizar una función de pérdida

\[
\mathcal{L}(\theta)
\]

pero utilizando el menor número posible de etiquetas.

Es decir,

\[
\min_{\theta}
\mathcal{L}(\theta)
\]

sujeto a

\[
|L|
\]

lo más pequeño posible.

En otras palabras:

> Obtener el mismo rendimiento utilizando menos datos etiquetados.

---

# Query Strategy

La gran pregunta de Active Learning es:

> ¿Qué muestra debo etiquetar ahora?

La función que responde esa pregunta recibe el nombre de

**Query Strategy**.

Formalmente,

\[
x^*
=
\arg\max_{x\in U}
S(x)
\]

donde

- \(S(x)\) es una puntuación (score)
- el punto con mayor score es seleccionado

Toda la diferencia entre algoritmos de Active Learning está precisamente en cómo se define esa función \(S(x)\).

---

# Pool-based Active Learning

Es el enfoque más utilizado.

Existe un gran conjunto de ejemplos no etiquetados.

```
xxxxxxxxxxxxxxxxxxxx
xxxxxxxxxxxxxxxxxxxx
xxxxxxxxxxxxxxxxxxxx
```

El algoritmo observa todos ellos y escoge únicamente uno (o unos pocos).

```
xxxxxxxxXxxxxxxxxxxx
```

Luego solicita su etiqueta.

Es el esquema utilizado por la mayoría de investigaciones actuales.

---

# Beneficios

- Reduce costos de etiquetado.
- Disminuye tiempo experimental.
- Aprovecha mejor expertos humanos.
- Permite entrenar buenos modelos con menos datos.
- Es especialmente útil cuando obtener etiquetas es caro.

---

# Desventajas

- Requiere múltiples ciclos de entrenamiento.
- Puede depender mucho de la estrategia de selección.
- Algunas estrategias exploran poco el espacio de búsqueda.
- Un mal inicio puede sesgar todo el proceso.

---

# Aplicaciones

- Diagnóstico médico.
- Descubrimiento de materiales.
- Exploración minera.
- Visión computacional.
- Procesamiento de lenguaje natural.
- Vehículos autónomos.
- Bioinformática.
- Astronomía.
- Robótica.
- Computación cuántica aplicada al aprendizaje.