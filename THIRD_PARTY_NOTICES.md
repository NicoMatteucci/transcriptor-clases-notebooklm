# Avisos y licencias de terceros (`THIRD_PARTY_NOTICES`)

Este repositorio contiene **únicamente código fuente propio, scripts y documentación** bajo licencia [MIT](LICENSE).  
**No** redistribuye entornos virtuales (`.venv/`), paquetes Python compilados, pesos de modelos (`ggml-*.bin` / Whisper / Silero VAD), binarios de `whisper.cpp`, DLLs de Vulkan ni ejecutables de `FFmpeg`. Cada usuario instala o descarga esos componentes desde sus fuentes oficiales en tiempo de instalación/ejecución.

## Dependencias Python (instaladas vía `requirements.txt`)

Versiones y licencias verificadas desde los metadatos y archivos `LICENSE` de los paquetes instalados en el entorno de desarrollo:

| Componente | Versión ref. | Rol en el proyecto | Licencia declarada | Fuente oficial | Nota de distribución |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`faster-whisper`** | `1.2.1` | Motor de transcripción ASR en CPU (`int8`, secuencial y `BatchedInferencePipeline`) y GPU NVIDIA CUDA | MIT | https://github.com/SYSTRAN/faster-whisper | Instalado por el usuario vía `pip` (no redistribuido aquí) |
| **`ctranslate2`** *(transitiva)* | `4.9.3` | Motor de inferencia C++ usado internamente por `faster-whisper` | MIT | https://github.com/OpenNMT/CTranslate2 | Instalado por el usuario vía `pip` |
| **`onnxruntime`** *(transitiva)* | `1.32.0` | Runtime ONNX usado por el filtro Silero VAD integrado en `faster-whisper` | MIT | https://onnxruntime.ai | Instalado por el usuario vía `pip` |
| **`huggingface_hub`** *(transitiva)* | `2.8.0` | Descarga y caché local de modelos desde Hugging Face | Apache-2.0 | https://github.com/huggingface/huggingface_hub | Instalado por el usuario vía `pip` |
| **`tokenizers`** *(transitiva)* | `0.23.3` | Tokenización rápida usada por `faster-whisper` | Apache-2.0 | https://github.com/huggingface/tokenizers | Instalado por el usuario vía `pip` |
| **`av` (PyAV)** | `18.1.1` | Bindings Python de FFmpeg usados por `faster-whisper` para decodificar audio | **BSD-3-Clause** *(ver nota sobre FFmpeg abajo)* | https://github.com/PyAV-Org/PyAV | Instalado por el usuario vía `pip` (no redistribuido aquí) |
| **`numpy`** *(transitiva)* | `2.5.5` | Operaciones numéricas sobre buffers de audio | BSD-3-Clause *(incluye componentes 0BSD / MIT / Zlib / CC0-1.0)* | https://github.com/numpy/numpy | Instalado por el usuario vía `pip` |
| **`tqdm`** *(transitiva)* | `4.70.2` | Barras de progreso usadas por `huggingface_hub` / `faster-whisper` | MPL-2.0 AND MIT | https://github.com/tqdm/tqdm | Instalado por el usuario vía `pip` |
| **`customtkinter`** | `6.0.0` | Interfaz gráfica moderna de escritorio en modo oscuro | MIT *(archivo `LICENSE` y repo oficial; el wheel PyPI 6.0.0 reporta CC0-1.0 en metadatos heredados)* | https://github.com/TomSchimansky/CustomTkinter | Instalado por el usuario vía `pip` |
| **`darkdetect`** *(transitiva)* | `0.8.0` | Detección de tema claro/oscuro del sistema usada por `customtkinter` | BSD-3-Clause | https://github.com/albertosottile/darkdetect | Instalado por el usuario vía `pip` |
| **`packaging`** *(transitiva)* | `26.4` | Parseo de versiones usado por dependencias Python | Apache-2.0 OR BSD-2-Clause | https://github.com/pypa/packaging | Instalado por el usuario vía `pip` |

> **Nota importante sobre `av` (PyAV):** el código Python/Cython de PyAV está licenciado bajo **BSD-3-Clause**, pero sus wheels precompilados para Windows empaquetan librerías compartidas de **FFmpeg** (`av.libs/*.dll`, incluyendo bibliotecas compiladas bajo **LGPL / GPL** según los códecs habilitados, como `libx264` y `libx265`). Este repositorio **no** incluye ni redistribuye esos wheels ni dichas DLLs.

## Herramientas externas, motores y modelos

| Componente | Rol en el proyecto | Licencia declarada | Fuente oficial | Nota de distribución |
| :--- | :--- | :--- | :--- | :--- |
| **`FFmpeg`** (binario externo en `PATH`) | Extracción de audio `.opus` / `.wav` mono 16 kHz vía `pipe:0` o temporal | **LGPL v2.1+ / GPL v2+ o v3+** (según la compilación instalada por el usuario, p. ej. `Gyan.FFmpeg`) | https://ffmpeg.org/legal.html · https://github.com/FFmpeg/FFmpeg | Invocado como proceso externo; el usuario lo instala por separado |
| **`whisper.cpp`** (upstream) | Motor C/C++ con backend Vulkan usado para aceleración en GPU AMD | MIT | https://github.com/ggml-org/whisper.cpp | No redistribuido en este repositorio |
| **Modelos OpenAI Whisper** (y conversiones `ggml` en Hugging Face) | Pesos de reconocimiento de voz (`base`, `small`, `medium`, `large-v3`, `large-v3-turbo`, cuantizaciones `q5_0` / `q5_1` / `q8_0`) | MIT | https://github.com/openai/whisper · https://huggingface.co/ggerganov/whisper.cpp | Descargados localmente por el usuario en `models/` o caché de HF |
| **Silero VAD** (`ggml-silero-v6.2.0.bin`) | Detección de actividad vocal para saltear silencios largos en `faster-whisper` y `whisper.cpp` | MIT | https://github.com/snakers4/silero-vad · https://huggingface.co/ggml-org/whisper-vad | Descargado localmente por el usuario en `models/` |
| **`eviscerations/whisper-windows-mcp`** *(fuente comunitaria Vulkan #1 en `setup_gpu_vulkan.ps1`)* | Fuente opcional de descarga del build Windows x64 Vulkan (`whisper-vulkan-win-x64.zip`) | **Licencia dual**: MIT para uso personal, educativo y no comercial; requiere licencia comercial separada (`COMMERCIAL-LICENSE.md`) para uso comercial *(verificar términos en el repo de origen)* | https://github.com/eviscerations/whisper-windows-mcp | Descargado bajo demanda por `setup_gpu_vulkan.ps1`; no redistribuido aquí |
| **`jerryshell/whisper.cpp-windows-vulkan-bin`** *(fuente comunitaria Vulkan #2)* | Fuente alternativa opcional de binarios Windows Vulkan | Sin archivo `LICENSE` explícito — **verificar licencia en el repositorio de origen antes de redistribuir binarios** | https://github.com/jerryshell/whisper.cpp-windows-vulkan-bin | Descargado bajo demanda como fallback; no redistribuido aquí |
| **`DomoticX/whisper.cpp-windows-vulkan`** *(fuente comunitaria Vulkan #3)* | Fuente alternativa opcional de binarios Windows Vulkan | Sin archivo `LICENSE` explícito — **verificar licencia en el repositorio de origen antes de redistribuir binarios** | https://github.com/DomoticX/whisper.cpp-windows-vulkan | Descargado bajo demanda como fallback; no redistribuido aquí |

## Notas si decidís empaquetar o redistribuir una build standalone

Si en el futuro empaquetás una versión distribuible que incluya `.venv/`, ruedas de `PyAV`, binarios de `FFmpeg`, `whisper-cli.exe` o modelos:

1. **Conservá los avisos de copyright y textos de licencia** de todos los paquetes MIT, BSD y Apache-2.0 (incluyendo `NOTICE` si aplica).
2. **Revisá las obligaciones de LGPL / GPL** de `FFmpeg` y de las DLLs empaquetadas por los wheels de `PyAV` (por ejemplo, provisión de código fuente correspondiente o uso de compilaciones LGPL sin códecs GPL como `libx264`/`libx265`).
3. **Verificá los términos de los binarios comunitarios de `whisper.cpp` Vulkan** (en especial la cláusula no comercial de `eviscerations/whisper-windows-mcp` y la ausencia de licencia explícita en los otros dos repositorios) o compilá `whisper.cpp` directamente desde el código fuente oficial (`ggml-org/whisper.cpp`, licencia MIT).

## Uso responsable del contenido procesado

Esta herramienta está pensada para procesar grabaciones personales, material propio o clases/charlas respecto de las cuales el usuario cuente con derechos o autorización de uso. Los derechos de propiedad intelectual sobre videos, audios y transcripciones generadas pertenecen a sus respectivos autores o instituciones.
