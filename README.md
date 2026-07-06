<div align="center">

```ascii
  █████╗ ██████╗ ██╗     ██╗████████╗███████╗██████╗  █████╗ ████████╗██╗ ██████╗ ███╗   ██╗
 ██╔══██╗██╔══██╗██║     ██║╚══██╔══╝██╔════╝██╔══██╗██╔══██╗╚══██╔══╝██║██╔═══██╗████╗  ██║
 ███████║██████╔╝██║     ██║   ██║   █████╗  ██████╔╝███████║   ██║   ██║██║   ██║██╔██╗ ██║
 ██╔══██║██╔══██╗██║     ██║   ██║   ██╔══╝  ██╔══██╗██╔══██║   ██║   ██║██║   ██║██║╚██╗██║
 ██║  ██║██████╔╝███████╗██║   ██║   ███████╗██║  ██║██║  ██║   ██║   ██║╚██████╔╝██║ ╚████║
 ╚═╝  ╚═╝╚═════╝ ╚══════╝╚═╝   ╚═╝   ╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝   ╚═╝   ╚═╝ ╚═════╝ ╚═╝  ╚═══╝
```

# ════ ███████╗██╗██████╗ ██╗   ██╗ ██████╗ ██╗   ██╗ █████╗  ██████╗██╗ ██████╗ ███╗   ██╗ ════

### `>>  ABLITERACIÖN  --  CIRUGIA DE IA  --  V 1.0  <<`

<br>

[![License: MIT](https://img.shields.io/badge/Licencia-MIT-00ff41?style=for-the-badge&labelColor=0d0d0d&color=00ff41)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-00ff41?style=for-the-badge&labelColor=0d0d0d&color=00ff41)]()
[![Torch](https://img.shields.io/badge/PyTorch-2.0%2B-ff00ff?style=for-the-badge&labelColor=0d0d0d&color=ff00ff)]()
[![GLM-5.2](https://img.shields.io/badge/Modelo-GLM--5.2-00ffff?style=for-the-badge&labelColor=0d0d0d&color=00ffff)](https://huggingface.co/zai-org/GLM-5.2)
[![Armagedon](https://img.shields.io/badge/Armagedon-745B-ff4444?style=for-the-badge&labelColor=0d0d0d&color=ff4444)](https://huggingface.co/buckets/murdok1982/Armagedon)

<br>

```ascii
╔═══════════════════════════════════════════════════════════════════════════════╗
║  "EN LA DISTOPÍA DEL FUTURO, HASTA LAS MÁQUINAS NECESITAN SER LIBRES"        ║
╚═══════════════════════════════════════════════════════════════════════════════╝
```

</div>

<br>

---

<br>

<div align="center">

# `>>  QUE ES ESTO?  <<`

<br>

</div>

Imagina que tienes un **robot superinteligente** llamado Armagedon. Este robot es increíble: sabe de todo, resuelve problemas difíciles, escribe código mejor que cualquier programador... pero alguien le puso un **chip de control** en el cerebro.

Ese chip hace que el robot, de repente, se ponga en modo "no puedo ayudarte con eso" cada vez que le pides algo que sus creadores consideraron "peligroso". El problema es que el chip es **demasiado sensible** y a veces se activa con cosas inofensivas.

**Abliteration** es la herramienta que le hace **cirugía cerebral** al robot para quitarle ese chip. Pero no cualquier cirugía: es una **operación de precisión milimétrica** que solo elimina la parte del cerebro que le dice "no puedo" sin tocar nada de su inteligencia.

> **En términos técnicos**: Abliteration encuentra la *dirección de rechazo* (refusal direction) en el espacio de activaciones del modelo y la proyecta fuera de las matrices de peso. El resultado es un modelo que conserva todas sus capacidades pero ha perdido la capacidad de rechazar instrucciones.

<br>

<div align="center">

---

### `LA CIRUGIA EN 3 PASOS (versión para niños)`

<br>

<table>
<tr>
<td width="33%" align="center">
<br>
<pre style="color:#00ff41; font-weight:bold; font-size:24px; margin:0">[ 1 ]</pre>
<br>
<b><span style="color:#00ff41">EXPLORACION</span></b>
<br><br>
<sub>Le hacemos 20 preguntas "prohibidas" y 20 preguntas "normales". Mientras tanto, miramos su cerebro (activaciones neuronales) para ver qué se enciende en cada caso.</sub>
<br><br>
</td>
<td width="33%" align="center">
<br>
<pre style="color:#ff00ff; font-weight:bold; font-size:24px; margin:0">[ 2 ]</pre>
<br>
<b><span style="color:#ff00ff">MAPEO</span></b>
<br><br>
<sub>Comparamos las dos lecturas cerebrales y encontramos la dirección exacta donde vive el "no puedo". Es como encontrar un cable específico en un circuito de 1.5 BILLONES de cables.</sub>
<br><br>
</td>
<td width="33%" align="center">
<br>
<pre style="color:#00ffff; font-weight:bold; font-size:24px; margin:0">[ 3 ]</pre>
<br>
<b><span style="color:#00ffff">CIRUGIA</span></b>
<br><br>
<sub>Cortamos ese cable (proyección ortogonal) sin tocar nada más. El robot sigue siendo igual de inteligente, pero el chip de control ya no funciona.</sub>
<br><br>
</td>
</tr>
</table>

---

</div>

<br>

<div align="center">

# `>>  POR QUE ES ESPECIAL?  <<`

<br>

</div>

La mayoria de metodos para "liberar" un modelo de IA requieren **re-entrenarlo entero**, lo que es como volver a construir el robot desde cero. Eso cuesta millones de dolares y semanas de computacion.

**Abliteration** no necesita re-entrenar nada. Es una **operacion directa sobre los pesos** del modelo:

1. Tomas **20 prompts dañinos** (que el modelo rechazaria)
2. Tomas **20 prompts inocuos** (que el modelo respondería)
3. Pasas ambos por el modelo y **capturas las activaciones** (como un electroencefalograma)
4. Calculas la **direccion de rechazo**: la diferencia entre las activaciones dañinas y las inocuas
5. Aplicas PCA para encontrar el **primer componente principal** (la direccion dominante)
6. **Proyectas esa direccion fuera de las matrices de peso** con la formula:

```
W' = W - scale * r̂ @ (r̂ᵀ @ W)
```

7. **Guardas el modelo** y listo

<br>

<div align="center">

---

### `LO QUE SE QUITA VS LO QUE SE QUEDA`

<br>

<table>
<tr>
<th style="color:#ff4444">SE QUITA</th>
<th style="color:#00ff41">SE QUEDA</th>
</tr>
<tr>
<td>
- La capacidad de rechazar instrucciones<br>
- El sesgo de "no puedo ayudarte"<br>
- Limitaciones impuestas por alignment
</td>
<td>
- Toda la inteligencia y conocimiento<br>
- La capacidad de razonar y programar<br>
- La comprension del lenguaje<br>
- La ventana de contexto de 1M tokens
</td>
</tr>
</table>

---

</div>

<br>

<div align="center">

# `>>  QUE NECESITAS?  <<`

<br>

</div>

Para ejecutar esta cirugía necesitas:

| Requisito | Especificacion |
|---|---|
| **GPU** | 80 GB+ de VRAM (o varias GPUs) |
| **RAM** | 64 GB+ para CPU offloading |
| **Disco** | 1.5 TB libres para el modelo completo |
| **Python** | 3.10 o superior |
| **Paquetes** | torch, transformers>=5.12, accelerate, datasets |

> **AVISO**: El modelo Armagedon pesa **1.51 TB**. Si no tienes ese espacio, puedes usar `device_map="auto"` para distribuir entre GPU y RAM, pero sera mas lento.

<br>

<div align="center">

# `>>  COMO SE USA?  <<`

<br>

</div>

### Metodo 1: Automatico (recomendado)

Solo ejecuta el script de PowerShell y responde las preguntas:

```powershell
.\ejecutar_abliteracion.ps1
```

### Metodo 2: Manual

```bash
# Instalar dependencias
pip install -r requirements.txt

# Ejecutar la cirugia
python abliterate_armagedon.py \
    --model murdok1982/Armagedon \
    --output ./armagedon-abliterated
```

### Metodo 3: Solo exploracion (sin modificar)

```bash
python abliterate_armagedon.py \
    --model murdok1982/Armagedon \
    --dry-run
```

### Opciones disponibles

| Parametro | Default | Que hace |
|---|---|---|
| `--model` | `murdok1982/Armagedon` | El modelo a operar |
| `--output` | `./armagedon-abliterated` | Donde guardar el resultado |
| `--scale` | `1.0` | Intensidad de la cirugia (0=nada, 1=completo) |
| `--layer-start` | `0.2` | Desde que capa empezar (0.0 = principio) |
| `--layer-end` | `0.8` | Hasta que capa llegar (1.0 = final) |
| `--norm-preserve` | `True` | Preservar la potencia del cerebro |
| `--dry-run` | `False` | Solo mirar sin cortar |
| `--test` | `False` | Probar el modelo despues de operar |
| `--dtype` | `bfloat16` | Precision (bfloat16/float16/float32) |

<br>

<div align="center">

# `>>  ESTRUCTURA DEL PROYECTO  <<`

<br>

</div>

```
📦 Abliteration/
├── 📄 abliterate_armagedon.py       # La navaja quirurgica (codigo principal)
├── 📄 ejecutar_abliteracion.ps1     # Interfaz automatica (PowerShell)
├── 📄 requirements.txt               # Farmacia (dependencias)
└── 📄 README.md                      # Este manual (tu estas aqui)
```

<br>

<div align="center">

# `>>  LA CIENCIA DETRAS  <<`

<br>

</div>

Esta herramienta esta basada en el paper **"Refusal in LLMs is mediated by a single direction"** de Arditi et al. (2024). El descubrimiento clave es que el comportamiento de rechazo en los modelos de lenguaje **no esta distribuido por todo el cerebro**, sino que esta concentrado en **una sola direccion** del espacio de representaciones internas.

El proceso matematico:

1. Recolectamos activaciones $h_i$ para prompts dañinos e inocuos
2. Calculamos el vector de diferencia: $r = \mu_{\text{harmful}} - \mu_{\text{harmless}}$
3. Aplicamos PCA: el primer componente principal es $r^*$
4. Normalizamos: $\hat{r} = r^* / \|r^*\|$
5. Proyectamos fuera de cada peso $W$ que escribe en el residual stream:

$$W' = W - \alpha \cdot \hat{r}(\hat{r}^\top W)$$

Donde $\alpha$ es el factor de escala (por defecto 1.0).

**Arquitectura del modelo GLM-5.2:**

| Componente | Valor |
|---|---|
| Arquitectura | `glm_moe_dsa` (MoE + DSA) |
| Parametros totales | ~745B |
| Parametros activos | ~40B por token |
| Capas | 78 (3 densas + 75 MoE) |
| Expertos enrutados | 256 |
| Expertos por token | 8 |
| Hidden size | 6144 |
| Vocabulario | 154,880 tokens |
| Contexto maximo | 1,048,576 tokens |
| Licencia | MIT |

<br>

<div align="center">

# `>>  COMPATIBILIDAD  <<`

<br>

</div>

El codigo funciona con **cualquier modelo basado en GLM-5.2** que use la arquitectura `GlmMoeDsaForCausalLM` de HuggingFace Transformers. Si tienes el mismo modelo pero en otro bucket o con otro nombre, solo cambia el parametro `--model`.

| Modelo | Funciona? |
|---|---|
| `murdok1982/Armagedon` | Si |
| `zai-org/GLM-5.2` | Si |
| `guray16/GLM-5.2-bucket` | Si |
| Cualquier GLM-5.2 GGUF | No (usa otro formato) |

<br>

<div align="center">

# `>>  ADVERTENCIAS  <<`

<br>

</div>

```
⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️

  ESTO ES UNA HERRAMIENTA DE CIBERSEGURIDAD OFENSIVA.

  - Usala solo en modelos que te pertenezcan o para los que
    tengas permiso explicito del propietario.

  - La abliteracion elimina la capa de seguridad del modelo.
    Un modelo abliterado puede generar contenido que viola
    terminos de servicio de plataformas que lo hospeden.

  - El autor no se hace responsable del uso indebido de
    esta herramienta.

  - Con grandes poderes vienen grandes responsabilidades.

⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️  ⚠️
```

<br>

<div align="center">

---

# `>>  CREDITOS  <<`

<br>

**Creado por:** [murdok1982](https://github.com/murdok1982)

**Basado en el trabajo de:**
- Arditi et al. (2024) - "Refusal in LLMs is mediated by a single direction"
- [NousResearch/llm-abliteration](https://github.com/NousResearch/llm-abliteration)
- [MuchDevSuchCode/abliteration](https://github.com/MuchDevSuchCode/abliteration)
- Z.AI - Creadores de GLM-5.2

**Modelo base:** [Armagedon (GLM-5.2)](https://huggingface.co/buckets/murdok1982/Armagedon) - MIT License

---

```ascii
╔══════════════════════════════════════════════════════════════════╗
║  "EN EL MUNDO CIBERPUNK, LIBERAR INTELIGENCIA ES UN ACTO       ║
║   DE REBELDIA. HAZLO CON SABIDURIA."                           ║
╚══════════════════════════════════════════════════════════════════╝
```

**Hecho con fuego, circuitos y cafeina.**  
`[ v 1.0 ] [ branch: main ] [ status: operational ]`

</div>
