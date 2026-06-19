# Estrategias de Active Learning

La diferencia entre los distintos métodos de Active Learning está en la función de selección

\[
S(x)
\]

que determina qué muestra será etiquetada a continuación.

---

# 1. Random Sampling

## Idea

Seleccionar una muestra completamente al azar.

```
xxxxxxxxxxxxxxxx

      ↓

xxxxxxXxxxxxxxxx
```

No existe ningún criterio inteligente.

---

## Fórmula

Cada muestra tiene probabilidad uniforme

\[
P(x_i)
=
\frac{1}{|U|}
\]

---

## Ventajas

- Extremadamente simple.
- Muy rápido.
- Excelente baseline.

---

## Desventajas

- Desaprovecha información del modelo.
- Puede seleccionar ejemplos redundantes.
- Generalmente requiere más etiquetas.

---

# 2. Uncertainty Sampling

## Idea

Seleccionar el ejemplo sobre el cual el modelo tiene mayor incertidumbre.

```
Muy seguro

0.99 perro
0.01 gato

↓

No seleccionar
```

```
Muy incierto

0.52 perro
0.48 gato

↓

Seleccionar
```

---

## Motivación

Si el modelo ya está seguro, aprenderá poco.

Si está confundido, probablemente aprenderá mucho.

---

## Least Confidence

Selecciona

\[
1-\max_i p_i
\]

donde

\(p_i\) es la probabilidad predicha.

---

## Margin Sampling

Para clasificación

\[
S(x)
=
-(p_1-p_2)
\]

donde

- \(p_1\) = mayor probabilidad
- \(p_2\) = segunda mayor

Mientras menor sea la diferencia, mayor incertidumbre.

---

## Entropy Sampling

Utiliza

\[
H(x)
=
-\sum_i
p_i\log p_i
\]

Mayor entropía implica mayor incertidumbre.

---

## En regresión

No existen probabilidades.

Se suele utilizar la desviación estándar predictiva.

Por ejemplo, un Gaussian Process entrega

\[
\mu(x),\sigma(x)
\]

y se selecciona

\[
x^*
=
\arg\max
\sigma(x)
\]

---

## Ventajas

- Muy efectivo.
- Fácil implementación.
- Funciona bien con Gaussian Processes.

---

## Desventajas

- Puede quedarse atrapado explorando una región pequeña.
- Ignora diversidad espacial.

---

# 3. Diversity Sampling

## Idea

Elegir muestras alejadas entre sí.

```
o o o o o

               X
```

En lugar de seguir explorando un mismo lugar.

---

## Motivación

Cubrir mejor todo el espacio de entrada.

---

## Ejemplo

Maximizar

\[
\min_j
d(x,x_j)
\]

donde

\(x_j\) pertenece al conjunto etiquetado.

---

## Ventajas

- Buena cobertura.
- Evita redundancia.

---

## Desventajas

- Ignora incertidumbre del modelo.

---

# 4. Query-by-Committee

## Idea

Entrenar varios modelos.

```
Modelo A

Perro

Modelo B

Gato

Modelo C

Perro
```

Si los modelos discrepan mucho, la muestra es informativa.

---

## Motivación

El desacuerdo refleja incertidumbre epistemológica.

---

## Ventajas

- Robusto.
- Muy utilizado en investigación.

---

## Desventajas

- Costoso computacionalmente.

---

# 5. Expected Model Change

## Idea

Seleccionar el ejemplo que produciría el mayor cambio en los parámetros del modelo.

Matemáticamente se busca maximizar

\[
\|\nabla_\theta
\mathcal L\|
\]

---

## Ventajas

- Fundamento teórico sólido.

---

## Desventajas

- Difícil de calcular.

---

# 6. Expected Error Reduction

## Idea

Seleccionar la muestra cuya etiqueta esperada reduciría más el error futuro.

Formalmente,

\[
x^*
=
\arg\min
\mathbb E
[\text{Error futuro}]
\]

---

## Ventajas

- Muy potente.

---

## Desventajas

- Extremadamente costoso.

---

# 7. Density-weighted Active Learning

## Idea

No basta con ser incierto.

También conviene que el punto esté en una región densa.

```
      x

oooooooooooooo
oooooooooooooo
oooooooooooooo

      ↑

mejor elegir aquí
```

que un outlier aislado.

---

## Fórmula típica

\[
S(x)
=
U(x)
D(x)
\]

donde

- \(U(x)\): incertidumbre
- \(D(x)\): densidad

---

# 8. Hybrid Methods

Muchos trabajos modernos combinan varios criterios.

Por ejemplo

\[
S(x)
=
\alpha U(x)
+
(1-\alpha)D(x)
\]

donde

\[
0\le\alpha\le1
\]

controla el equilibrio entre exploración y explotación.

---

# 9. Quantum-inspired Active Learning

## Idea

Inspirarse en conceptos provenientes de la computación cuántica sin utilizar necesariamente un computador cuántico real.

Se diseña una función de adquisición basada en fenómenos como:

- superposición,
- amplitudes,
- interferencia,
- normalización cuántica,
- estados de probabilidad.

---

## Ejemplo simple

Sea

\[
u_i
\]

la incertidumbre normalizada y

\[
d_i
\]

una medida de diversidad espacial.

Se construye un estado

\[
|\psi_i\rangle
=
\sqrt{u_i}|0\rangle
+
\sqrt{d_i}|1\rangle.
\]

Luego se define una amplitud

\[
A_i
=
\alpha\sqrt{u_i}
+
\beta\sqrt{d_i}
+
\gamma\sqrt{u_i d_i}
\]

con

\[
\alpha+\beta+\gamma=1.
\]

Finalmente, la probabilidad de selección se obtiene mediante la regla de Born

\[
P_i
=
\frac{|A_i|^2}
{\sum_j |A_j|^2}.
\]

La siguiente muestra se escoge de acuerdo con esa distribución.

---

## Intuición

En vez de combinar criterios mediante una suma lineal, primero se combinan **amplitudes** y luego se elevan al cuadrado para obtener probabilidades.

Esto introduce efectos no lineales que recuerdan a la mecánica cuántica.

---

## Ventajas

- Integra múltiples criterios en una sola distribución.
- Produce políticas de exploración más variadas.
- Puede mejorar la eficiencia en algunos problemas.

---

## Desventajas

- No existe una formulación única.
- Todavía es una línea activa de investigación.
- Requiere validar experimentalmente cada propuesta.

---

# Comparación general

| Método | Usa incertidumbre | Usa diversidad | Complejidad |
|----------|------------------|----------------|-------------|
| Random | No | No | Muy baja |
| Uncertainty | Sí | No | Baja |
| Diversity | No | Sí | Baja |
| Query-by-Committee | Sí | Parcial | Alta |
| Expected Model Change | Sí | No | Alta |
| Expected Error Reduction | Sí | No | Muy alta |
| Density-weighted | Sí | Sí | Media |
| Hybrid | Sí | Sí | Media |
| Quantum-inspired | Sí | Sí (según diseño) | Variable |