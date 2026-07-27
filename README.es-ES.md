# Agente Médico (Medical Doctor Agent)

https://github.com/user-attachments/assets/89bb706b-3430-44d6-8912-6378edeb94d9

> Este repositorio contiene el proyecto final de mi equipo, con una calificación de **97/100**, para la asignatura de **Aprendizaje por Refuerzo (Reinforcement Learning)** en la **Universidad de Tecnología de Sídney** (UTS), impartida por el [Prof. Asoc. Nabin Sharma](https://profiles.uts.edu.au/Nabin.Sharma).

## I. Introducción

El sistema de respuesta a preguntas clínicas requiere un razonamiento verificable y salidas legibles por máquina, pero los LLM de propósito general a menudo producen razonamientos desestructurados o respuestas frágiles. Presentamos un _pipeline de post-entrenamiento de dos etapas_ que transforma LMs pequeños en razonadores médicos estructurados:

-   Primero, el **Ajuste Fino Supervisado (SFT)** entrena la gramática de respuesta, razonando dentro de `<THINK>…</THINK>` seguido de una decisión médica final en `<ANSWER>…</ANSWER>`.
-   Luego, implementamos la **Optimización de Política Relativa de Grupo** ([GRPO](https://arxiv.org/pdf/2402.03300)) con una [configuración de multi-recompensa](#III-sistema-de-multi-recompensa) que optimiza simultáneamente: **(i)** la adherencia estricta al formato, **(ii)** crédito parcial por el formato, y **(iii)** la corrección semántica de la respuesta a través de un [verificador LLM](https://huggingface.co/FreedomIntelligence/medical_o1_verifier_3B) que gestiona alias clínicos y diferencias de redacción.

Utilizamos LoRA para actualizaciones eficientes de parámetros y un objetivo **Dr. GRPO** independiente de la longitud para evitar el acoplamiento entre recompensa y longitud. Evaluado en [MedQA-USMLE](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options) (n=1,273) y [MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa) (n=4,183), nuestro mejor modelo (**Qwen3-1.7B-Instruct** + [GRPO](https://arxiv.org/pdf/2402.03300)) alcanza una precisión de coincidencia exacta del 49.41% y 46.07%, respectivamente, con un cumplimiento de formato cercano al 100%; [GRPO](https://arxiv.org/pdf/2402.03300) también supera a [PPO](https://arxiv.org/abs/1707.06347) en ambos conjuntos de datos. Estos hallazgos demuestran que el [GRPO](https://arxiv.org/pdf/2402.03300) guiado por verificadores y multi-señales mejora consistentemente la precisión fáctica mientras asegura que las salidas sean interpretables y se ajusten a las plantillas, ofreciendo una ruta práctica hacia sistemas de razonamiento médico compactos y confiables.

## II. Solución Propuesta

![](./images/solution.png)

Los modelos serán ajustados para producir salidas estructuradas con una sección de razonamiento envuelta en etiquetas `<THINK>` para la lógica paso a paso, seguida de una respuesta médica precisa en etiquetas `<SOLUTION>`. Diseñamos un pipeline de dos etapas, **Ajuste Fino Supervisado (SFT)** seguido de **Aprendizaje por Refuerzo (RL)**, para transformar los LLM en razonadores médicos estructurados:

-   **Fase 1 - SFT**: El objetivo aquí no es enseñar al modelo a ser un solucionador médico todavía, sino enseñarle la gramática de nuestra salida deseada. Para ello, utilizamos un [dataset](https://huggingface.co/datasets/FreedomIntelligence/medical-o1-reasoning-SFT) de múltiples problemas médicos con trazas de razonamiento de alta calidad, formateados con nuestras etiquetas personalizadas `<THINK>` y `<SOLUTION>`. Esto obliga al modelo a aprender la plantilla estructural que definimos.
-   **Fase 2 - RL**: Aquí es donde refinamos la lógica utilizando **RL**. Ahora que el modelo ya sabe cómo estructurar su respuesta, utilizamos [GRPO](https://arxiv.org/pdf/2402.03300) y este [dataset de preguntas médicas](https://huggingface.co/datasets/FreedomIntelligence/medical-o1-verifiable-problem) para enseñarle a razonar con precisión y llegar a la respuesta médica correcta.

[GRPO](https://arxiv.org/pdf/2402.03300) es una técnica de RL SOTA diseñada para superar limitaciones clave del [PPO](https://arxiv.org/abs/1707.06347) tradicional. Específicamente, [PPO](https://arxiv.org/abs/1707.06347) puede sufrir de una alta carga de memoria debido a su dependencia de la red de valor y a la inestabilidad en la estimación de la función de valor. [GRPO](https://arxiv.org/pdf/2402.03300) aborda estos problemas eliminando la necesidad de una función de valor aprendida, utilizando en su lugar una **estimación de ventaja relativa de grupo** a través de múltiples respuestas. Esto no solo reduce el costo computacional, sino que también mejora la estabilidad y escalabilidad del entrenamiento.

Otra desventaja de [PPO](https://arxiv.org/abs/1707.06347) es que depende de un modelo de recompensa que asigna **una puntuación absoluta a una generación**. Hay dos problemas con esto:

-   Primero, el modelo de recompensa puede basarse en juicios humanos que generalmente carecen de criterios explícitos y requieren una costosa anotación humana.
-   Segundo, puede ser inestable ya que el LLM podría aprender a **hackear** la recompensa. Por ejemplo, puede generar respuestas muy largas si la longitud está correlacionada con una puntuación más alta. La solución aquí es definir una lista de recompensas verificables más pequeñas, no una única recompensa final omnicomprensiva.

Con [GRPO](https://arxiv.org/pdf/2402.03300), ya generamos **un grupo de respuestas** para cada prompt, ¿cierto? En lugar de puntuar cada una de forma aislada, las evaluamos en relación unas con otras con nuestro [sistema de multi-recompensa](#III-sistema-de-multi-recompensa):

-   Este **Aprendizaje por Refuerzo con Recompensas Verificables** nos permitirá eliminar aún más la necesidad de un modelo de recompensa y reemplazar la evaluación humana subjetiva por señales objetivas y confiables.
-   Esta comparación relativa es mucho más estable y optimiza directamente lo que queremos: un mejor razonamiento, no solo una puntuación más alta.

## III. Sistema de Multi-Recompensa

![](./images/rewards.png)

Nuestra innovación principal es este diseño de multi-recompensa. Una sola recompensa no es suficiente para capturar los matices de un buen razonamiento médico. Diseñamos un **panel de 4 jueces expertos** trabajando en paralelo, cada uno evaluando la salida del modelo desde una perspectiva diferente:

1.  El primero es el **Formateador Estricto**, que evalúa estrictamente el cumplimiento del formato para imponer la estructura. Otorga una recompensa grande solo si la respuesta completa se adhiere perfectamente a nuestra estructura `THINK` y `ANSWER`.

2.  El segundo es el **Formateador Parcial**, que otorga crédito parcial por etiquetas incompletas. Si el modelo falla en la estructura completa, pero por ejemplo, incluye correctamente la etiqueta `</THINK>`, sigue recibiendo una pequeña cantidad de crédito.

3.  El tercero, y también **el más importante**. Verificará si la respuesta en la etiqueta `<ANSWER>` es correcta o no. Dada la prevalencia de alias en el dominio médico, los métodos de coincidencia exacta (comúnmente aplicados en matemáticas) serían impracticables aquí. En su lugar, como sugiere [HuatuoGPT-o1](https://arxiv.org/pdf/2412.18925), utilizamos un [verificador LLM](https://huggingface.co/FreedomIntelligence/medical_o1_verifier_3B) y le solicitamos que realice la validación, devolviendo una probabilidad de qué tan cerca está la predicción de la respuesta real (ground-truth). Diseñamos esta función para que sea sofisticada, otorgando puntuación completa para una probabilidad alta, crédito parcial para aproximaciones cercanas y una penalización fuerte para respuestas incorrectas para evitar el exceso de confianza.

Al combinar estas 3 señales, podemos evitar la sobre-optimización de un solo aspecto, lo que podría conducir al problema del "reward hacking". La política relativa de grupo de [GRPO](https://arxiv.org/pdf/2402.03300) puede navegar los complejos compromisos entre formato, corrección, legibilidad y optimizar mediante la clasificación de completaciones, lo que conduce a un modelo de razonamiento mucho más capaz y confiable.

## IV. Mejora del Objetivo GRPO

![](./images/grpo.png)

En comparación con la formulación original en el artículo de [DeepSeekMath](https://arxiv.org/pdf/2402.03300), seguimos la [guía de GRPO de Hugging Face](https://huggingface.co/docs/trl/main/en/grpo_trainer#computing-the-loss) y realizamos algunas mejoras adicionales al objetivo de [GRPO](https://arxiv.org/pdf/2402.03300) para un entrenamiento más eficiente:

-   Primero, podemos calcular la _media_ a nivel de _grupo_ y la _desviación estándar (std)_ a nivel de _lote (batch)_. Esta estrategia de escalado permite un moldeado de recompensa más robusto, como se evidencia en este [artículo](https://huggingface.co/papers/2508.08221).
-   Segundo, no utilizamos el término de **divergencia KL**, motivados por varios estudios recientes que mostraron que el término **KL** no es esencial para el entrenamiento con [GRPO](https://arxiv.org/pdf/2402.03300). Por lo tanto, se ha convertido en una práctica común excluirlo.
-   Por último, este [artículo](https://huggingface.co/papers/2503.20783) ha demostrado que la formulación inicial de [GRPO](https://arxiv.org/pdf/2402.03300) introduce un **sesgo de longitud de respuesta**. Para solucionar esto, propusieron dividir por un **presupuesto de generación constante** en lugar de la longitud de la secuencia, por lo que empleamos esta pérdida [Dr.GRPO](https://huggingface.co/papers/2503.20783) aquí para mejorar aún más la estabilidad, evitando que el modelo se sesgue hacia respuestas más largas o cortas, centrándose puramente en la calidad del contenido.

## V. Resultados Experimentales

![](./images/results.png)

👉 Puedes consultar nuestras [diapositivas](./slides.pdf) y el [informe completo](./report.pdf) para más detalles sobre la metodología y el análisis de los resultados.

## VI. Referencias

**1. [HuatuoGPT-o1](https://github.com/FreedomIntelligence/HuatuoGPT-o1)**:

-   Adaptamos muchas ideas de su trabajo sobre razonamiento médico con LLMs.
-   Utilizamos su enfoque de [PPO](https://arxiv.org/abs/1707.06347) como línea base para comparar con nuestra solución [GRPO](https://arxiv.org/pdf/2402.03300). Cabe notar que utilizamos un modelo más pequeño aquí debido a las restricciones computacionales del entorno de Colab Pro.

**2. Cookbook de Hugging Face**:

-   [Documentación de GRPO Trainer](https://huggingface.co/docs/trl/main/en/grpo_trainer#computing-the-loss).
-   [Post-entrenamiento de un LLM para razonamiento con GRPO en TRL](https://huggingface.co/learn/cookbook/fine_tuning_llm_grpo_trl).
-   [HuatuoGPT-o1 Medical RAG and Reasoning](https://huggingface.co/learn/cookbook/medical_rag_and_reasoning): Seguimos esto para construir nuestra demo con capacidades de RAG.

**3. Documentación de Unsloth**:

> Utilizamos principalmente [Unsloth](https://docs.unsloth.ai/) para implementar nuestro entrenamiento [GRPO](https://arxiv.org/pdf/2402.03300).

-   [Guía de Aprendizaje por Refuerzo (RL)](https://docs.unsloth.ai/get-started/reinforcement-learning-rl-guide).

-   [Notebooks de GRPO (Reasoning RL)](https://docs.unsloth.ai/get-started/unsloth-notebooks#grpo-reasoning-rl-notebooks): Aprendimos mucho de estos notebooks.
