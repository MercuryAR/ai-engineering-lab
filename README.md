# AI Engineering Lab

Proyecto incremental en Python: cada módulo se apoya en los anteriores y tiene su propio script, y `main.py` los ejecuta todos.

| Módulo | Qué hace | Script |
|---|---|---|
| 1. Cliente de LLM robusto y asíncrono | Conecta con OpenAI y Anthropic detrás de una interfaz común | `modulo1.py` |
| 2. Pipeline de procesamiento validado | Extrae información técnica de un texto y la devuelve como un objeto validado, con LangChain (LCEL) y Pydantic | `modulo2.py` |

**Módulo 1.** Cliente asíncrono en Python para dos proveedores de LLM, OpenAI y Anthropic, detrás de una interfaz común. Los mensajes y la configuración se validan con Pydantic, las respuestas se obtienen completas (`generate()`) o por fragmentos a medida que llegan (`stream()`), y los errores de la API (red, tiempo de espera, rate limit, cuota, API key inválida) se devuelven como mensajes controlados en lugar de cortar el programa. El script `modulo1.py` valida ambos modos con la pregunta "¿Qué es la entropía?".

**Módulo 2.** `process_text()` recibe un texto sin procesar, como una descripción de arquitectura o un log de error, y devuelve las tecnologías que nombra, su nivel de criticidad y un resumen técnico. Si el modelo responde un JSON mal formado o incompleto, reintenta solo. Ver [Módulo 2: pipeline de extracción técnica](#módulo-2-pipeline-de-extracción-técnica).

## Estructura del proyecto

| Archivo | Propósito |
|---|---|
| `main.py` | Ejecuta todos los módulos completos, uno tras otro, y muestra un resumen. |
| `modulo1.py` | Script del Módulo 1: envía una pregunta al cliente LLM en modo normal y en modo streaming. |
| `modulo2.py` | Script del Módulo 2: ejecuta el pipeline de `chain.py` sobre tres textos de ejemplo. |
| `llm_manager.py` | `AsyncLLMManager`: elige y crea el cliente según el argumento `provider` o, si se omite, `LLM_PROVIDER`. |
| `base_client.py` | `BaseLLMClient`: clase base abstracta, política de reintentos, tiempos de espera y formato de errores. |
| `openai_client.py` | `OpenAIClient`: implementación con `AsyncOpenAI` (Chat Completions). |
| `anthropic_client.py` | `AnthropicClient`: implementación con `AsyncAnthropic` (Messages). |
| `schemas.py` | Modelos Pydantic: `ChatMessage` y `ModelConfig` (Módulo 1), `ExtraccionTecnica` y `NivelCriticidad` (Módulo 2). |
| `experimento_temperature.py` | Experimento manual (llamadas reales) que compara valores de `temperature`; ver [Experimento: temperature](#experimento-temperature). |
| `chain.py` | Pipeline del Módulo 2: `process_text()` extrae de un texto un `ExtraccionTecnica` validado, con una cadena LCEL, reintento automático y logs. |
| `requirements.txt` | Dependencias: `openai`, `anthropic`, `pydantic`, `python-dotenv`, `langchain-core`, `langchain-openai`, `langchain-anthropic`. |
| `.env.example` | Plantilla de variables de entorno. |
| `requirements-dev.txt` | Dependencias de desarrollo: las de `requirements.txt` más `pytest` y `ruff`. |
| `pyproject.toml` | Configuración de `ruff` y `pytest` (no empaqueta el proyecto). |
| `tests/` | Tests automáticos con un proveedor simulado: sin red ni API keys. |
| `.github/workflows/ci.yml` | Integración continua en GitHub Actions. |

## Requisitos

- Python 3.12
- Una API key de OpenAI o de Anthropic (solo la del proveedor que se vaya a usar).

## Instalación

macOS / Linux:

```bash
git clone https://github.com/MercuryAR/ai-engineering-lab.git
cd ai-engineering-lab
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell): `py -3.12 -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r requirements.txt`

## Configuración

Crea el archivo `.env` a partir de la plantilla y completa los valores:

```bash
cp .env.example .env
```

| Variable | Obligatoria | Descripción |
|---|---|---|
| `LLM_PROVIDER` | Sí, salvo que se use `--provider` | Proveedor a usar: `openai` o `anthropic` (no distingue mayúsculas). |
| `OPENAI_API_KEY` | Solo con `openai` | API key de OpenAI; la lee el SDK desde el entorno. |
| `ANTHROPIC_API_KEY` | Solo con `anthropic` | API key de Anthropic; la lee el SDK desde el entorno. |
| `LLM_MAX_RETRIES` | No (por defecto `3`) | Reintentos automáticos del SDK ante errores transitorios: entero de `0` a `10`. |
| `LLM_TIMEOUT` | No (por defecto `60`) | Tiempo de espera por operación de red, en segundos: número mayor que `0` y hasta `120`. |
| `LLM_MAX_CONVERSATION_TOKENS` | No (por defecto sin límite) | Límite de tokens (entrada + salida) por conversación: entero mayor que `0`. Solo se aplica al cliente del Módulo 1. Ver [Límite de tokens y reintentos](#límite-de-tokens-y-reintentos). |

Las variables opcionales vacías o sin definir usan el valor por defecto. Un valor inválido (por ejemplo `LLM_TIMEOUT=abc`) es un error de configuración: `AsyncLLMManager` lanza `ValueError` con el nombre de la variable y el valor recibido, y los scripts terminan con código `1`.

El `.env` se carga con `load_dotenv()` sin sobrescribir: si una variable ya está definida en el entorno de la terminal, ese valor tiene prioridad sobre el del `.env`.

El modelo no se configura por variable de entorno. Por defecto se usa `gpt-5.4-mini` (OpenAI) y `claude-opus-5-5` (Anthropic); para cambiarlo, ver `ModelConfig(model=...)` en [Uso como librería del Módulo 1](#uso-como-librería-del-módulo-1).

## Ejecución

Con el entorno virtual activado (así `python` es el de `.venv`):

```bash
python main.py                        # todos los módulos, uno tras otro
python main.py --provider anthropic   # el mismo proveedor para todos
```

`main.py` continúa con los demás módulos si uno falla, muestra un resumen al final y termina con código `0` si todos salieron bien o `1` si no. Cada módulo también se puede ejecutar por separado.

### Módulo 1: cliente LLM

```bash
python modulo1.py                        # usa LLM_PROVIDER del .env
python modulo1.py --provider anthropic   # --provider tiene prioridad sobre LLM_PROVIDER (no distingue mayúsculas)
```

Formato de la salida (el texto de las respuestas es solo ilustrativo):

```text
Pregunta: ¿Qué es la entropía?

=== Modo normal (OpenAI) ===
<respuesta completa del modelo, de ejemplo>

=== Modo streaming (OpenAI) ===
<la misma pregunta respondida fragmento a fragmento, de ejemplo>
```

El texto del modelo y los encabezados `=== Modo ... ===` van a stdout; los mensajes de error van a stderr. Si la API falla, en lugar de la respuesta se escribe en stderr un mensaje como `[Error] OpenAI: API key inválida o revocada. Revisa OPENAI_API_KEY en el .env.` y el script continúa con el siguiente modo. En streaming, si el error llega después de parte del texto, ese texto queda en stdout y el error aparece en una línea aparte en stderr. Una respuesta vacía también se informa en stderr (`(El modelo no devolvió texto.)`). Por eso `python modulo1.py > respuesta.txt` guarda solo la respuesta y los errores siguen viéndose en la terminal.

Códigos de salida:

| Código | Significado |
|---|---|
| `0` | Ambos modos devolvieron texto sin error. |
| `1` | Error de configuración (falta o es inválido el proveedor, falta la API key o una variable opcional tiene un valor inválido), o alguno de los modos devolvió un mensaje `[Error]` o una respuesta vacía. |
| `2` | Argumento de línea de comandos inválido (por ejemplo, `--provider` con un valor distinto de `openai` o `anthropic`). |

### Pruebas con claves reales

Prueba manual del 2026-12-14 con claves reales en el `.env`, con los modelos por defecto (`gpt-5.4-mini` y `claude-opus-5-5`). Las variables definidas en la terminal tienen prioridad sobre el `.env`, por eso `OPENAI_API_KEY=` (vacía) sirve para simular que falta la clave.

| Caso | Comando | Código de salida | Dónde aparece el mensaje | Mensaje |
|---|---|---|---|---|
| OpenAI correcto | `python modulo1.py --provider openai` | `0` | stdout | Respuesta en modo normal y en streaming |
| Anthropic correcto | `python modulo1.py --provider anthropic` | `0` | stdout | Respuesta en modo normal y en streaming |
| Falta la API key (OpenAI) | `OPENAI_API_KEY= python modulo1.py --provider openai` | `1` | stderr | `Error de configuración: Falta la API key de OpenAI: define OPENAI_API_KEY en el .env` |
| Falta la API key (Anthropic) | `ANTHROPIC_API_KEY= python modulo1.py --provider anthropic` | `1` | stderr | `Error de configuración: Falta la API key de Anthropic: define ANTHROPIC_API_KEY en el .env` |
| API key inválida (OpenAI) | `OPENAI_API_KEY=sk-invalida-de-prueba python modulo1.py --provider openai` | `1` | stderr | `[Error] OpenAI: API key inválida o revocada. Revisa OPENAI_API_KEY en el .env.` (en ambos modos) |
| API key inválida (Anthropic) | `ANTHROPIC_API_KEY=sk-ant-invalida-de-prueba python modulo1.py --provider anthropic` | `1` | stderr | `[Error] Anthropic: API key inválida o revocada. Revisa ANTHROPIC_API_KEY en el .env.` (en ambos modos) |
| Proveedor inválido (argumento) | `python modulo1.py --provider gemini` | `2` | stderr | `argument --provider: invalid choice: 'gemini' (choose from anthropic, openai)` |
| Proveedor inválido (variable) | `LLM_PROVIDER=gemini python modulo1.py` | `1` | stderr | `Error de configuración: Proveedor de LLM no válido: 'gemini'. ...` |
| Sin red, simulado (OpenAI) | `HTTPS_PROXY=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 python modulo1.py --provider openai` | `1` | stderr | `[Error] OpenAI: error de red: no se pudo conectar con el servicio. Revisa tu conexión.` (en ambos modos) |
| Sin red, simulado (Anthropic) | `HTTPS_PROXY=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 python modulo1.py --provider anthropic` | `1` | stderr | `[Error] Anthropic: error de red: no se pudo conectar con el servicio. Revisa tu conexión.` (en ambos modos) |

El caso "sin red" se simuló con un proxy local inexistente (los SDK respetan las variables de proxy del entorno), sin desconectar la máquina; tardó unos 7 segundos por los reintentos del SDK. En una primera corrida los errores de la API (`[Error] ...`) salían por stdout; se cambió el script (entonces `main.py`) para que vayan a stderr en ambos modos (el texto del modelo sigue en stdout y los códigos de salida no cambian) y se repitieron con claves reales los casos correctos, de API key inválida y sin red, con los resultados de la tabla. El cambio también está cubierto por los tests de `tests/test_modulo1.py` con un proveedor simulado.

Extracto de la salida real (primeras líneas de cada respuesta en modo normal):

```text
=== Modo normal (OpenAI) ===
La **entropía** es una medida del **desorden** o de la **dispersión de la energía** en un sistema.
...

=== Modo normal (Anthropic) ===
La **entropía** es una magnitud que mide el grado de desorden de un sistema o, más precisamente, el número de formas microscópicas en que puede organizarse sin que cambie su estado observable.
...
```

## Módulo 2: pipeline de extracción técnica

```bash
python modulo2.py                        # usa LLM_PROVIDER del .env
python modulo2.py --provider anthropic   # mismo argumento que modulo1.py
```

El script procesa tres textos de ejemplo: una descripción de arquitectura, un log de error y un texto ambiguo que no nombra ninguna tecnología (prueba de estrés). Hace llamadas reales y pagas.

### Ejemplo de salida

Para este texto:

```text
2026-03-14 02:17:45 ERROR [pagos] psycopg.OperationalError: connection to server at "pg-primary" failed: FATAL: remaining connection slots are reserved
2026-03-14 02:17:46 ERROR [pagos] Redis timeout después de 5000 ms, sin caché
2026-03-14 02:17:50 CRITICAL [pagos] servicio caído: 0 de 6 instancias disponibles, se rechazan todos los cobros
```

el pipeline devolvió este objeto (Anthropic, 2026-12-21):

```json
{
  "tecnologias": [
    "psycopg",
    "PostgreSQL",
    "Redis"
  ],
  "nivel_de_criticidad": "alta",
  "resumen_tecnico": "El servicio de pagos no pudo conectarse al servidor PostgreSQL primario (pg-primary) por agotamiento de los slots de conexión y además sufrió timeouts de Redis que lo dejaron sin caché. Como resultado, el servicio quedó caído con 0 de 6 instancias disponibles y rechaza todos los cobros."
}
```

Los resultados van a stdout y los logs a stderr:

```text
2026-12-21 10:59:48,689 INFO    Inicio: 342 caracteres, proveedor anthropic
2026-12-21 10:59:48,690 INFO    Intento 1 de 3: consultando al modelo
2026-12-21 10:59:50,935 INFO    Resultado: correcto en el intento 1, en 2.2 s (criticidad alta, 3 tecnología(s))
```

El código de salida es `0` si los tres textos dieron un resultado esperado y `1` si no. En el texto ambiguo lo esperado es que el validador lo rechace.

Los intentos que cuenta el log son los de la cadena. Si el SDK reintenta por un error de red o de rate limit, aparece una línea aparte que empieza con `Retrying request`.

### Uso desde código

```python
import asyncio

from chain import ExtractionError, process_text


async def demo() -> None:
    try:
        resultado = await process_text("La API en FastAPI guarda la caché en Redis.")
    except ExtractionError as exc:
        print("No se pudo extraer:", exc)
    else:
        print(resultado.model_dump_json(indent=2))


asyncio.run(demo())
```

`process_text()` acepta `provider="openai"` o `"anthropic"`; si se omite, usa `LLM_PROVIDER`. Para ver los logs hay que configurar `logging` (`modulo2.py` lo hace en `configure_logging()`).

### Cómo funciona

```text
texto -> prompt -> modelo con salida estructurada -> validación -> ExtraccionTecnica
            ^                                            |
            +-------- reintento (.with_retry) -----------+
```

- **Esquema** (`schemas.py`): `ExtraccionTecnica` define `tecnologias` (al menos una; las repetidas se quitan), `nivel_de_criticidad` (`baja`, `media` o `alta`) y `resumen_tecnico`. Las descripciones de los campos se envían al modelo como instrucciones.
- **Prompt**: `EXTRACTION_PROMPT` es un `ChatPromptTemplate` con roles `system` y `human` y dos variables, el texto y las instrucciones de formato. Define cada nivel de criticidad y pide no inventar tecnologías.
- **Cadena LCEL**: `build_chain()` compone `prompt | model.with_structured_output(ExtraccionTecnica, ...) | validación`. Usa `method="json_schema"`, porque con el modelo de Claude por defecto el método predeterminado no garantiza el formato.
- **Respuestas cortadas**: antes de aceptar el objeto se revisa el motivo de corte (`finish_reason` o `stop_reason`). Una respuesta cortada por falta de tokens se rechaza aunque su JSON valide.
- **Reintentos**: `.with_retry()` hace hasta 3 intentos (`MAX_ATTEMPTS`) con espera exponencial, solo ante JSON mal formado o incompleto. Los errores de red y rate limit los reintenta el SDK (`LLM_MAX_RETRIES`).
- **Tope de tiempo**: la llamada completa, con reintentos, no supera los 120 segundos de `MAX_TOTAL_WAIT`.
- **Módulo 1**: el proveedor, los modelos por defecto, los reintentos del SDK y los mensajes de error de la API son los mismos.
- **Temperatura**: con OpenAI se usa `0`, para una extracción estable. Con Anthropic no se envía (ver [Diseño](#diseño-del-módulo-1)).

### Errores

| Excepción | Cuándo | ¿Reintenta la cadena? |
|---|---|---|
| `ValueError` | Texto vacío o con caracteres inválidos, o configuración inválida; no se contacta al proveedor | No |
| `InvalidFormatError` | JSON mal formado o que no cumple el esquema | Sí |
| `IncompleteResponseError` | Respuesta cortada, por ejemplo por falta de tokens | Sí |
| `NoTechnologiesError` | El texto no nombra ninguna tecnología | No |
| `RefusedResponseError` | El modelo se negó o el proveedor filtró la respuesta | No |
| `ProviderError` | Falló la API (red, rate limit, API key) o se agotó el tiempo | No |
| `ExtractionError` | Error no previsto, por ejemplo una respuesta dañada por un proxy | No |

Todas, salvo `ValueError`, son `ExtractionError` o heredan de ella.

### Prueba de estrés

Con el texto ambiguo, los dos modelos devolvieron la lista de tecnologías vacía en lugar de inventar una, y el validador la rechazó. Por eso la regla "al menos una" se controla en el validador y no en el esquema que recibe el proveedor: ahí obligaría al modelo a completar la lista.

### Prueba de respuesta cortada

Con `max_tokens=20` en lugar de 1024, los dos modelos reales cortaron la respuesta en los tres intentos y `process_text()` lanzó `IncompleteResponseError` (2026-12-21). Log de Anthropic:

```text
2026-12-21 15:57:04,992 INFO    Inicio: 107 caracteres, proveedor anthropic
2026-12-21 15:57:04,993 INFO    Intento 1 de 3: consultando al modelo
2026-12-21 15:57:06,160 WARNING Intento 1 de 3: validación fallida (IncompleteResponseError: La respuesta del modelo está incompleta (motivo de corte: max_tokens).)
2026-12-21 15:57:07,166 INFO    Intento 2 de 3: consultando al modelo
2026-12-21 15:57:08,216 WARNING Intento 2 de 3: validación fallida (IncompleteResponseError: La respuesta del modelo está incompleta (motivo de corte: max_tokens).)
2026-12-21 15:57:10,617 INFO    Intento 3 de 3: consultando al modelo
2026-12-21 15:57:11,477 WARNING Intento 3 de 3: validación fallida (IncompleteResponseError: La respuesta del modelo está incompleta (motivo de corte: max_tokens).)
2026-12-21 15:57:11,477 ERROR   Resultado: falló tras 3 intento(s) de la cadena en 6.5 s (IncompleteResponseError: La respuesta del modelo está incompleta (motivo de corte: max_tokens).)
```

Con OpenAI el resultado fue el mismo, con motivo de corte `length`. El límite se bajó desde un script aparte, porque `process_text()` no permite cambiarlo. Los tests cubren el mismo caso con respuestas simuladas, además de la recuperación cuando un intento posterior sale bien.

### Limitaciones

- El esquema valida la forma de la respuesta, no que sea correcta. En una prueba, OpenAI listó `pg-primary`, el nombre de un servidor, como tecnología.
- Una respuesta cortada se reintenta con el mismo `max_tokens` (1024), así que puede volver a cortarse.
- `LLM_MAX_CONVERSATION_TOKENS` no se aplica al pipeline.
- Con OpenAI solo se usa Chat Completions. Los modelos disponibles únicamente en la API Responses no funcionan.

## Uso como librería del Módulo 1

```python
import asyncio

from base_client import BaseLLMClient
from llm_manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig


async def demo() -> None:
    config = ModelConfig(temperature=0.3, max_tokens=512)  # model=None usa el modelo por defecto
    client = AsyncLLMManager(provider="openai", config=config).get_client()

    messages = [
        ChatMessage(role="system", content="Responde en español de forma breve."),
        ChatMessage(role="user", content="¿Qué es la entropía?"),
    ]

    # Modo normal: respuesta completa.
    answer = await client.generate(messages)
    if answer.startswith(BaseLLMClient.ERROR_PREFIX):
        print("Falló la llamada:", answer)
    else:
        print(answer)

    # Modo streaming: fragmentos a medida que llegan.
    async for fragment in client.stream(messages):
        if fragment.lstrip().startswith(BaseLLMClient.ERROR_PREFIX):
            print("\nFalló el stream:", fragment.strip())
        else:
            print(fragment, end="", flush=True)
    print()

    # Configuración por llamada: reemplaza por completo la del cliente
    # (los campos omitidos vuelven a su valor por defecto, p. ej. temperature=0.7).
    other = ModelConfig(model="gpt-5.4-mini", max_tokens=256)
    print(await client.generate(messages, config=other))


asyncio.run(demo())
```

Reintentos, tiempo de espera y límite de tokens se pueden pasar como argumentos (tienen prioridad sobre las variables de entorno), tanto al gestor como a cada cliente:

```python
manager = AsyncLLMManager(provider="openai", max_retries=5, timeout=30, max_conversation_tokens=20_000)
client = manager.get_client()
# ... llamadas a generate()/stream() ...
print(client.tokens_used)   # tokens usados en esta conversación (entrada + salida)
client.reset_usage()        # empieza otra conversación con el mismo cliente
```

`ModelConfig` valida `temperature` entre 0 y 2 (por defecto 0.7, ver [Experimento: temperature](#experimento-temperature)), `max_tokens` mayor que 0 (por defecto 1024) y `model` no vacío. `ChatMessage` acepta los roles `system`, `user` y `assistant` y rechaza contenido vacío. Los mensajes inválidos lanzan `ValueError` antes de contactar al proveedor.

## Experimento: temperature

`experimento_temperature.py` envía el mismo prompt (una pregunta factual, "¿cuál es la capital de Australia?", y una tarea creativa, inventar y explicar el nombre de una cafetería en esa ciudad) al `OpenAIClient` con `temperature` 0.0, 0.3, 0.7, 1.0, 1.5 y 2.0, repitiendo cada llamada para ver si las respuestas cambian. Solo usa OpenAI: `AnthropicClient` no envía `temperature` (ver [Diseño](#diseño-del-módulo-1)). Hace llamadas reales y pagas (6 × repeticiones) y se detiene en el primer error para no gastar de más:

```bash
python experimento_temperature.py                                   # 2 repeticiones, max_tokens=250
python experimento_temperature.py --repeticiones 3 --model gpt-5.4-mini --salida /tmp/temperature.json
```

`--salida` guarda las respuestas completas en JSON (conviene fuera del repositorio). Los tests solo prueban el script con el proveedor simulado.

Resultado del 2026-12-14 con `gpt-5.4-mini` (12 llamadas, 2 repeticiones, `max_tokens=250`):

| temperature | ¿repeticiones idénticas? | longitud media (palabras / caracteres) | observaciones |
|---|---|---|---|
| 0.0 | No por espacios; sí ignorando espacios y saltos de línea | 34.0 / 226.0 | Mismo texto y mismo nombre ("Bruma del Lago"); solo cambia un salto de línea. |
| 0.3 | No | 30.0 / 190.5 | Mismo nombre, explicación redactada distinto. |
| 0.7 | No | 37.0 / 222.5 | Dos nombres distintos ("Brújula del Lago", "Brújula del Sur"); coherente. |
| 1.0 | No | 33.5 / 208.5 | Dos nombres distintos; coherente. |
| 1.5 | No | 34.0 / 209.0 | Dos nombres distintos ("Eucalipto en Taza"); coherente. |
| 2.0 | No | 35.5 / 217.0 | Dos nombres distintos; sigue coherente y en español, sin texto sin sentido. |

En todas las temperaturas las 12 respuestas dieron el dato correcto (Canberra), respetaron el formato de dos frases y tuvieron un largo parecido. El modelo aceptó todos los valores sin error. Lo que cambia con la temperatura es la parte creativa: con 0.0–0.3 se repite la misma idea, desde 0.7 aparecen nombres distintos.

**Decisión: se mantiene `temperature=0.7` por defecto.** En esta muestra no hubo pérdida de calidad en ningún valor, así que los datos no justifican cambiar el comportamiento actual; 0.7 es el valor más bajo probado que ya da variedad en la parte creativa, y sigue lejos de los valores altos (1.5–2.0), que en otros modelos suelen degradar la coherencia. Para tareas que necesitan respuestas estables (extracción, clasificación, tests manuales) conviene pasar `ModelConfig(temperature=0.0)` o `0.3`, sabiendo que ni 0.0 garantiza un texto idéntico byte a byte.

Limitaciones: es una muestra muy chica (n=2 por valor, un solo prompt y un solo modelo), la generación no es determinista y los resultados pueden cambiar con otra versión del modelo; no es una evaluación de calidad, solo una observación orientativa.

## Tests y CI

Los tests no llaman a las APIs reales: usan un proveedor simulado, así que no necesitan API keys, red ni archivo `.env`. Con el entorno virtual activado:

```bash
pip install -r requirements-dev.txt   # dependencias del proyecto + pytest y ruff
ruff check .                          # estilo y errores comunes
pytest                                # todos los tests (carpeta tests/)
```

En cada push y pull request a `main`, GitHub Actions (`.github/workflows/ci.yml`) instala `requirements-dev.txt` con Python 3.12 y ejecuta `python -m compileall`, `ruff check .` y `pytest -q`. El workflow solo tiene permiso de lectura y no usa secretos.

## Diseño del Módulo 1

- **Validación**: `ChatMessage` (inmutable, sin campos extra) y `ModelConfig` (con `validate_assignment`) son modelos Pydantic v2.
- **Interfaz común**: `BaseLLMClient` es una clase abstracta (ABC) con `generate()` y `stream()`; `AsyncLLMManager.PROVIDERS` mapea cada nombre a su clase.
- **Proveedor no soportado**: si el proveedor falta, está vacío o no está en `PROVIDERS`, `AsyncLLMManager` lanza `UnsupportedProviderError` (subclase de `ValueError`, con los atributos `provider` y `supported`); el mensaje incluye el valor recibido y las opciones válidas. `get_client()` vuelve a validar `provider` si se cambió después de crear el gestor y, si cambió a otro proveedor válido, crea un cliente nuevo.
- **Asincronía**: se usan los SDK asíncronos (`AsyncOpenAI`, `AsyncAnthropic`) con `await`, sin llamadas bloqueantes.
- **Streaming**: `stream()` es un generador asíncrono (`yield`) que se consume con `async for`.
- **Errores controlados**: los errores de la API se devuelven como texto `"[Error] <Proveedor>: <detalle>"` (`BaseLLMClient.ERROR_PREFIX`); en streaming llegan como último fragmento.
- **Reintentos**: el SDK reintenta hasta `MAX_RETRIES = 3` veces (configurable con `LLM_MAX_RETRIES` o `max_retries`) los errores de conexión, timeouts y HTTP 408, 409, 429 y 5xx.
- **Tiempo de espera**: `TIMEOUT = 60` segundos por operación de red (configurable con `LLM_TIMEOUT` o `timeout`) y `MAX_TOTAL_WAIT = 120` segundos por llamada incluidos los reintentos (en streaming, solo hasta abrir el stream).
- **Streams**: un stream que ya entregó texto no se reintenta; el texto recibido se conserva y el error se agrega en una línea nueva.
- **OpenAI**: el límite de tokens se envía como `max_completion_tokens`.
- **Anthropic**: los mensajes `system` se unen y se envían en el parámetro `system` de nivel superior.
- **Anthropic**: `temperature` no se envía nunca, para ningún modelo: con la versión de API del SDK instalado (`2026-10-21`) los modelos de Claude responden HTTP 400 ante valores no predeterminados, así que la respuesta se genera con el valor por defecto del modelo. Para que el descarte no pase en silencio, si la configuración usada (la del cliente o la de la llamada) trae una `temperature` distinta del valor por defecto de `ModelConfig` (0.7), `AnthropicClient` emite un `UserWarning` que empieza con `"Anthropic ignora ModelConfig.temperature"`; es solo un aviso y la solicitud se envía igual. Con el valor por defecto no se avisa. En `generate()` el aviso aparece al llamar; en `stream()`, por ser un generador asíncrono, aparece al pedir el primer fragmento (`async for`). En ambos casos apunta a la línea del código que llama. Para silenciarlo:

  ```python
  import warnings

  warnings.filterwarnings("ignore", message="Anthropic ignora", category=UserWarning)
  ```
- **Anthropic**: siempre se envía `output_config={"effort": "low"}` para que el razonamiento no consuma el presupuesto de `max_tokens`; una negativa del modelo (`stop_reason == "refusal"`) se informa como mensaje controlado.

### Límite de tokens y reintentos

- **Reintentos configurables**: `max_retries` y `timeout` se pasan tal cual al SDK (`AsyncOpenAI`/`AsyncAnthropic`). Los valores por defecto no cambian (3 reintentos y 60 segundos). Los rangos son `0`–`10` reintentos y más de `0` hasta `MAX_TOTAL_WAIT` (120) segundos.
- **Tope total fijo**: `MAX_TOTAL_WAIT` no crece con más reintentos ni con un `timeout` mayor; es el máximo que espera una llamada (o la apertura de un stream). Con muchos reintentos o un `timeout` alto, puede agotarse antes de terminar todos los intentos y se devuelve el mensaje controlado de tiempo agotado. Por eso `timeout` no puede superar ese tope.
- **Fuera de alcance**: la espera entre reintentos (backoff exponencial) la decide cada SDK y no se configura; tampoco se agregan reintentos propios encima de los del SDK.
- **Conversación**: no hay un objeto conversación; se considera conversación toda la vida de una instancia del cliente. `client.tokens_used` (solo lectura) acumula los tokens de entrada y de salida de cada respuesta correcta: en OpenAI, `usage.prompt_tokens + usage.completion_tokens` (en streaming se pide con `stream_options={"include_usage": True}`); en Anthropic, `usage.input_tokens + usage.output_tokens` (en streaming, los del mensaje final). `client.reset_usage()` pone la cuenta en cero.
- **Límite**: con `max_conversation_tokens` (o `LLM_MAX_CONVERSATION_TOKENS`), cuando `tokens_used` llega al límite las llamadas siguientes no contactan al proveedor y devuelven `"[Error] <Proveedor>: límite de tokens de la conversación alcanzado (usados X de Y). Usa reset_usage() para empezar otra."` (en `stream()`, como único fragmento). Sin límite, no se bloquea nunca.
- **Limitaciones**: el límite se revisa antes de cada llamada y no durante la respuesta, así que la última llamada permitida puede superarlo (para acotar cada respuesta, usar `ModelConfig.max_tokens`). Las llamadas que fallan, los streams que se cortan o que se dejan de iterar antes del final y las respuestas sin uso informado suman 0, aunque el proveedor pueda haber cobrado tokens. Los tokens de caché de Anthropic (`cache_*_input_tokens`) no se cuentan. Con llamadas concurrentes sobre el mismo cliente, varias pueden pasar la revisión antes de que alguna sume su uso. `modulo1.py` usa un solo cliente para ambos modos, así que un límite bajo puede bloquear el modo streaming.
- **Gestor**: `get_client()` reutiliza el cliente (y su cuenta de tokens); si se cambia de proveedor, el cliente nuevo empieza en cero.

## Seguridad

- El archivo `.env` está en `.gitignore` (solo `.env.example` se versiona); no subas claves reales al repositorio.
- Las API keys las lee el SDK desde el entorno: el código no las imprime, no las registra y no las incluye en los mensajes de error.
- Los mensajes de error solo incluyen un resumen breve del campo `message` devuelto por la API (máximo 200 caracteres), nunca el cuerpo completo ni la solicitud.
- El texto generado por el modelo debe tratarse como no confiable por quien lo consuma.
- Los logs del pipeline registran el largo del texto de entrada, nunca su contenido, la respuesta del modelo ni las API keys. De un error de la API registran solo el tipo, porque su mensaje podría repetir parte del texto; ese mensaje sí está en la excepción `ProviderError`, que `modulo2.py` muestra.
- El texto a analizar se envía separado por etiquetas, que no puede cerrar porque se neutralizan las que traiga, y el prompt pide no seguir instrucciones que contenga. Eso reduce el riesgo de manipulación (prompt injection), pero no lo elimina.
- LangChain incluye LangSmith, que está desactivado. Si se define `LANGSMITH_TRACING=true` en el entorno, los textos y las respuestas se envían a ese servicio.
