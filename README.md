# Transcriptor de Clases (ZIP o Video) para NotebookLM

Aplicación de escritorio y CLI en Python para **transcribir localmente clases grabadas y videos largos** (2+ horas / ~1 GB+) empaquetados en archivos `.zip` **sin descomprimir el archivo completo**, o desde **videos sueltos** (`.mp4`, `.mkv`, `.mov`, `.avi`, `.webm`, `.m4v`), generando transcripciones `.txt` limpias con timestamps, índice `00_INDICE.md` y metadatos listos para estudiar en **NotebookLM**.

### Qué resuelve y hardware soportado

- **Sin explotar el disco ni la nube:** extrae audio liviano mono 16 kHz vía streaming (`ffmpeg pipe:0` con fallback temporal atómico) y procesa todo 100 % en local.
- **Multi-motor para aprovechar tu hardware:**
  - **CPU multi-núcleo (`faster-whisper` `int8` + `BatchedInferencePipeline`)** — perfiles listos para CPU de escritorio (referencia: Intel Core i9-10850KF).
  - **GPU AMD en Windows (`whisper.cpp` con backend Vulkan + Silero VAD)** — perfiles optimizados para Radeon RX 5600 XT (6 GB VRAM) y otras GPU Vulkan, con instalador automático `setup_gpu_vulkan.ps1`.
  - **GPU NVIDIA (`faster-whisper` CUDA `float16`)**.
- **Reanudable y pensado para lotes largos:** saltea automáticamente clases ya listas (`[SKIP]`), ofrece re-transcripción selectiva (`--force`), limpieza opcional de bucles ASR, logs persistentes con watchdog `faulthandler` y una GUI en CustomTkinter con launcher nativo `.exe`.

## Instalación rápida (Windows)

```powershell
# 1. Clonar el repositorio y entrar a la carpeta del proyecto
git clone https://github.com/NicoMatteucci/transcriptor-clases-notebooklm.git
cd transcriptor-clases-notebooklm

# 2. Instalar FFmpeg (si aún no está en el PATH) y reiniciar la terminal
winget install Gyan.FFmpeg

# 3. Abrir la GUI (la primera vez crea .venv e instala requirements.txt automáticamente)
.\transcribir_gui.cmd

# 4. (Opcional) Compilar el launcher nativo TranscriptorClases.exe con icono propio
.\build_exe.ps1 -CreateDesktopShortcut
```

## Interfaz gráfica (GUI)

La forma más cómoda de usar el proyecto es con la aplicación de escritorio en modo oscuro (**CustomTkinter**):

1. Hacé doble clic en **`TranscriptorClases.exe`** (launcher nativo con icono propio, ver abajo cómo compilarlo) o en **`transcribir_gui.cmd`** (o ejecutá `.\transcribir_gui.cmd` desde PowerShell/CMD).
   - La primera vez, si falta `.venv` o todavía no está instalado `customtkinter`, el lanzador instala `requirements.txt` automáticamente en consola y luego abre la app.
   - En las aperturas siguientes se abre directo con `pythonw.exe`, sin dejar ninguna ventana negra detrás y con su propio icono en la ventana y en la barra de tareas (`AppUserModelID`).

### Compilar el launcher nativo (`TranscriptorClases.exe`) y el icono

Podés compilar el ejecutable liviano (~52 KB, usando `csc.exe` integrado en Windows, sin instalar Visual Studio ni PyInstaller) y crear un acceso directo en tu Escritorio:

```powershell
# Compilar TranscriptorClases.exe embebiendo assets\app_icon.ico
.\build_exe.ps1

# Compilar y crear acceso directo "Transcriptor de Clases" en el Escritorio
.\build_exe.ps1 -CreateDesktopShortcut

# Regenerar el icono multi-resolución (16, 32, 48, 64, 256 px) y recompilar
.\build_exe.ps1 -RegenerateIcon
```

*(El archivo `TranscriptorClases.exe` compilado se ignora en Git; el código fuente `launcher/TranscriptorLauncher.cs`, `build_exe.ps1`, `scripts/generate_icon.ps1` y `assets/app_icon.ico` sí quedan versionados.)*
2. **Desplegable multi-select flotante de videos y Drag & Drop:** elegí una **Carpeta**, un **Archivo `.zip`** o un **Video suelto** —o simplemente **arrastralo y soltalo sobre la ventana** (`WM_DROPFILES` nativo de Windows)— para habilitar el selector compacto **Videos** (p. ej. `15 / 15 videos seleccionados (15 ya listas)   ▾`) y el atajo rápido **`Solo pendientes`**.
   - Al hacer clic en el desplegable se abre un **panel flotante** con buscador en vivo por nombre (filtra sin perder la selección de los ocultos), botones **`Todos`**, **`Ninguno`** y **`Solo pendientes`**, checkboxes con tamaño/origen, badge compacto con modelo y RTF si ya existe su transcripción (p. ej. **`✓ small · 0.07x`** o **`✓ turbo-q5_0 · 0.05x`** gracias a `.manifest.json`, o **`✓ lista`** para `.txt` previos), botón **`Abrir .txt`** en cada clase lista para abrirla al instante y botón **`Listo`** (`Esc` o clic afuera para cerrar).
   - 1 video marcado usa `--target-video`, 2+ usan `--target-videos-file` temporal y todos procesan el lote completo; cambiar la **Carpeta salida** o terminar una corrida refresca los badges sin pisar tu selección actual.
   - El checkbox **`Re-transcribir`** (`--force`) permite volver a procesar los videos seleccionados sobrescribiendo su `.txt` existente (anulando el `[SKIP]` habitual).
3. **Tarjetas plegables, tooltips y consola expandible:** tanto **`▾ 1. Entrada`** como **`▾ 2. Motor y salida`** se pueden plegar en cualquier momento (incluso durante una corrida) dejando un resumen compacto de 1 línea en la cabecera y cediendo todo el alto libre a **Consola en vivo**.
   - El botón **`Compactar config`** / **`Expandir config`** pliega o despliega ambas tarjetas en un clic.
   - El checkbox **`Auto-plegar al iniciar`** (activado por defecto) compacta ambas tarjetas automáticamente al arrancar para maximizar la consola desde el primer segundo.
   - Todos los parámetros técnicos clave (`beam_size`, `batch_size`, `cpu_threads`, `num_workers`, VAD, `best_of`, flags Vulkan, `Re-transcribir`, `Limpiar bucles ASR`, `Conservar audio`, `Índice 00_INDICE.md`) incluyen **tooltips explicativos** al pasar el cursor.
4. **Persistencia automática (`config.json`):** al iniciar una corrida o cerrar la app, la GUI guarda automáticamente tu configuración, rutas, opciones y geometría de ventana en `config.json` (ignorado por Git en `.gitignore`). Si falta, está corrupto o alguna ruta guardada dejó de existir, vuelve de forma segura a los defaults; el botón **`Restaurar defaults`** resetea todos los valores en un clic.
5. Elegí el **Modo** (`CPU (i9-10850KF)` | `GPU AMD (Vulkan)` | `GPU NVIDIA (CUDA)`): al cambiar de modo se aplica automáticamente su preset recomendado, la lista de modelos compatible y los presets filtrados exclusivamente para ese modo.
   - **Presets CPU (`faster-whisper`):**
     - `i9-10850KF Turbo (Recomendado)`: `cpu`, `int8`, `small`, `10` hilos, `beam_size=1`, `batch_size=8`, VAD `500/250 ms`, sin contexto previo.
     - `i9-10850KF Rápido (Base)`: igual a Turbo pero con modelo `base` y `batch_size=8`.
     - `i9-10850KF Calidad (Medium)`: `cpu`, `int8`, `medium`, `beam_size=2`, secuencial (`batch_size=0`).
   - **Presets GPU AMD RX 5600 XT (`whisper.cpp` Vulkan — `6` hilos, `-bs 1`, `-bo 1`, `-sns`, `--vad`, `-mc 0`):**
     - `GPU AMD RX 5600 XT Sweet Spot (Turbo q5_0)`: `large-v3-turbo-q5_0`, `-nfa`, `COOPMAT=0`, `FP16` activo.
     - `GPU AMD RX 5600 XT Rápido (small-q5_1)`: `small-q5_1`, `-nfa`, `COOPMAT=0`.
     - `GPU AMD RX 5600 XT Turbo (Flash Attn ON)`: `large-v3-turbo-q5_0`, Flash Attention y CoopMat habilitados.
     - `GPU AMD RX 5600 XT Estable (Safe Mode)`: `large-v3-turbo-q5_0`, `-nfa`, `COOPMAT=0` y **`GGML_VK_DISABLE_F16=1`** (FP32).
   - **Preset GPU NVIDIA:**
     - `GPU NVIDIA (CUDA)`: `faster-whisper`, `cuda`, `float16`, `large-v3-turbo`, `beam_size=5`.
6. En modo **`GPU AMD (Vulkan)`**, el panel muestra la fila compacta de **estado en vivo** (`Vulkan DLL`, `whisper-cli+Vulkan`, `Modelo ggml`, `Silero VAD`), el sub-toggle **`▸ Opciones Vulkan`** (colapsado automáticamente cuando todo está listo y desplegado si falta algún requisito, con rutas de `whisper-cli.exe`/`ggml`/`Silero VAD`, `best_of` y flags Vulkan), **`Refrescar`** y el botón **"Preparar GPU AMD (Auto-setup)"**, que ejecuta `setup_gpu_vulkan.ps1` viendo todo el progreso en la consola integrada.
7. Abrí **Contexto (Electrónica)** para ver, editar o limpiar el `initial_prompt` y la nota ASR del `.txt` (viene pre-cargada para Electrónica Aplicada). En las opciones de salida también podés activar o desactivar **`Limpiar bucles ASR`** (`--clean-asr-loops`, activo por defecto) e **`Índice 00_INDICE.md`** (`--write-index`, activo por defecto).
8. **Notificaciones al terminar, aviso visual de salida, Detener/reanudar y logs persistentes:**
   - El toggle **`Avisar al terminar`** (en la cabecera de **Consola en vivo**, activo por defecto) reproduce un sonido nativo de Windows (`winsound`) y dispara una notificación toast en segundo plano con el resumen del lote (`OK / Skip / Errores` y tiempo total) al finalizar una transcripción (se omite si la detuviste manualmente o durante el setup de GPU).
   - Al finalizar una transcripción con clases listas, el botón **`Abrir carpeta`** se resalta con un borde verde pulsante sutil (y si `2. Motor y salida` está plegada, la señal también se refleja en `▸ 2. Motor y salida` hasta desplegarla). El resaltado se apaga automáticamente al abrir la carpeta, cambiar la carpeta de salida o iniciar otra corrida.
   - Al pulsar **Detener** (o cerrar la ventana confirmando), la GUI solicita primero un volcado de backtrace (`faulthandler`) al archivo de log y luego finaliza limpiamente el árbol de procesos (`ffmpeg` / `whisper-cli` / setup). Todos los `.txt` ya terminados quedan intactos y se saltean automáticamente con `[SKIP]` al reanudar.
   - Cada corrida guarda un log persistente con timestamps, heartbeat cada `15 s` y watchdog automático en `salida_clases/logs/` (accesible en un clic desde el botón **Abrir logs** arriba de la consola).
   - Al terminar, el indicador junto a **Consola en vivo** conserva el tiempo total de la corrida (`● Listo · HH:MM:SS`, `● Detenido · HH:MM:SS` o `● Error · HH:MM:SS`) hasta iniciar la siguiente.

### Capturas de pantalla

La carpeta `docs/screenshots/` está preparada para guardar capturas de la interfaz (por ejemplo `gui_principal.png`, `selector_videos.png` y `panel_vulkan.png`). Cuando agregues tus capturas `.png` en `docs/screenshots/`, podés enlazarlas directamente en esta sección.

## Modo CPU (`faster-whisper` batched) vs. Modo GPU AMD (`whisper.cpp` Vulkan)

### 1. Auto-setup de GPU AMD (Vulkan) con `setup_gpu_vulkan.ps1`

> **Aclaración importante:** los releases oficiales de `ggml-org/whisper.cpp` para Windows solo incluyen compilaciones CPU/CUDA (no traen backend Vulkan). Por eso el proyecto descarga un build comunitario Windows con Vulkan o te permite instalarlo manualmente.

Podés preparar todo en un solo comando desde PowerShell (o con el botón **"Preparar GPU AMD (Auto-setup)"** en la GUI):

```powershell
# Descarga whisper-cli.exe + DLLs Vulkan, ggml-large-v3-turbo-q5_0.bin y Silero VAD v6.2.0
.\setup_gpu_vulkan.ps1

# O eligiendo otro modelo cuantizado (ej. small-q5_1 o medium-q5_0)
.\setup_gpu_vulkan.ps1 -Model small-q5_1

# Si falta Visual C++ 2015-2022 Redistributable x64 (error 0xC0000135):
.\setup_gpu_vulkan.ps1 -InstallVCRedist
```

Qué deja listo el script (y dónde colocarlos si preferís instalación manual):
- **Binario comunitario Windows Vulkan** en `tools/whisper_cpp/` (`whisper-cli.exe`, `ggml-vulkan.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cpu.dll`, `whisper.dll`):
  - Fuente automática: [eviscerations/whisper-windows-mcp (releases)](https://github.com/eviscerations/whisper-windows-mcp/releases) (`whisper-vulkan-win-x64.zip`).
  - Alternativas manuales: [DomoticX/whisper.cpp-windows-vulkan](https://github.com/DomoticX/whisper.cpp-windows-vulkan) y [jerryshell/whisper.cpp-windows-vulkan-bin](https://github.com/jerryshell/whisper.cpp-windows-vulkan-bin).
- **Modelo `ggml-*.bin`** en `models/` desde [huggingface.co/ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp/tree/main).
- **Silero VAD** en `models/ggml-silero-v6.2.0.bin` desde [huggingface.co/ggml-org/whisper-vad](https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin).

### 2. Modelos `ggml` recomendados para Radeon RX 5600 XT (6 GB VRAM)

| Modelo (`-Model`) | Archivo en `models/` | Tamaño aprox. | Uso recomendado |
| :--- | :--- | :---: | :--- |
| **`large-v3-turbo-q5_0`** *(Default)* | `ggml-large-v3-turbo-q5_0.bin` | ~574 MB | Mejor equilibrio velocidad/precisión en español técnico |
| **`small-q5_1`** | `ggml-small-q5_1.bin` | ~190 MB | Máxima velocidad en GPU, ideal para pruebas rápidas |
| **`small-q8_0`** | `ggml-small-q8_0.bin` | ~264 MB | Rápido con mínima cuantización |
| **`medium-q5_0`** | `ggml-medium-q5_0.bin` | ~539 MB | Alternativa sólida a `large-v3-turbo-q5_0` |
| **`large-v3-turbo`** | `ggml-large-v3-turbo.bin` | ~1.6 GB | Precisión completa sin cuantizar (entra en 6 GB VRAM) |
| **`base-q5_1`** | `ggml-base-q5_1.bin` | ~60 MB | Ultra rápido para borradores |

> **Nunca uses modelos `*.en.bin` para clases en español:** solo entienden inglés y devuelven `[FOREIGN]`. Tanto `setup_gpu_vulkan.ps1` como `whisper_cpp_backend.py` los rechazan automáticamente cuando el idioma no es `en`.

### 3. Perillas de velocidad y estabilidad en `whisper.cpp` (AMD Windows)

- **`-bs 1 -bo 1`** (`--beam-size 1 --whisper-cpp-best-of 1`): evita que `-bs 1` quede penalizado por el default interno `-bo 5`.
- **`-mc 0`** (`--no-condition-on-previous-text`): corta bucles de repetición en clases largas.
- **`-sns`** (`--whisper-cpp-suppress-nst`): suprime tokens de no-voz.
- **`--vad --vad-model models/ggml-silero-v6.2.0.bin`** (`--whisper-cpp-vad`): saltea silencios largos igual que `vad_filter=True` en `faster-whisper`.
- **`-nfa` + `GGML_VK_DISABLE_COOPMAT=1` / `GGML_VK_DISABLE_COOPMAT2=1`**: activados por defecto para evitar bugs en drivers AMD Windows.
- **`GGML_VK_DISABLE_F16=1`** (`--whisper-cpp-disable-f16`, preset *Estable / Safe Mode*): fuerza FP32 si tu driver Adrenalin presenta artefactos o cierres en FP16.
- **Aviso de overlays en AMD Windows:** cerrá overlays de pantalla (como **FPS Monitor**, RivaTuner / MSI Afterburner o similares) si `whisper-cli.exe` se cierra inesperadamente al inicializar Vulkan.
- **Error `0xC0000135` (`STATUS_DLL_NOT_FOUND`):** instalá Visual C++ 2015–2022 Redistributable x64:
  ```powershell
  winget install -e --id Microsoft.VCRedist.2015+.x64
  ```

## Tip para NotebookLM (*Configurar chat*)

Además de la nota ASR opcional que se guarda al comienzo de cada `.txt`, podés pegar estas instrucciones en NotebookLM → **Configurar chat** (*Custom instructions*):

> *Las fuentes son transcripciones automáticas (ASR) de clases universitarias de Electrónica Aplicada en español. Pueden contener pequeños errores fonéticos u ortográficos en siglas, subíndices, unidades o ecuaciones (por ejemplo: Vbe, Vce, Vgs, Ic, gm, ro, rpi, CMRR, MOSFET, BJT, AOP, LM741, Widlar, Wilson, kHz, mA, uA, dB). Corregí e interpretá esos términos según el contexto técnico sin inventar datos que no figuren en las clases, y citá siempre los timestamps `[HH:MM:SS]` correspondientes.*

## Uso rápido por consola (Windows)

Usá **`.\transcribir.cmd`** directamente desde PowerShell o CMD (auto-crea `.venv` la primera vez y configura UTF-8):

```powershell
# 1 solo video exacto desde un .zip (rutas/nombres con espacios entre comillas dobles)
.\transcribir.cmd .\clases_drive.zip "Clase 01 - Introduccion.mp4"

# Lote completo de un .zip
.\transcribir.cmd .\clases_drive.zip

# Video suelto o carpeta mixta
.\transcribir.cmd .\Clase_01.mp4
.\transcribir.cmd .\carpeta_con_clases\

# Selección múltiple desde CLI usando un archivo UTF-8 (un basename exacto por línea; ignora vacías y #)
.\.venv\Scripts\python.exe main.py .\clases_drive.zip --target-videos-file .\seleccion.txt

# Re-transcribir aunque ya exista el .txt (--force / --overwrite)
.\.venv\Scripts\python.exe main.py .\clases_drive.zip --target-video "Clase 01 - Introduccion.mp4" --force

# Desactivar post-filtro de bucles ASR o índice 00_INDICE.md si preferís la salida cruda
.\.venv\Scripts\python.exe main.py .\clases_drive.zip --no-clean-asr-loops --no-write-index
```

## Salida optimizada para NotebookLM (`.manifest.json`, limpieza ASR y `00_INDICE.md`)

- **Transcripciones limpias (`salida_clases/transcripts/<clase>.txt`):** texto con encabezado, nota de contexto opcional y timestamps `[HH:MM:SS]` en modo `block` o `line`, sin metadatos ruidosos.
- **Limpieza opcional de bucles ASR (`--clean-asr-loops` / `--no-clean-asr-loops`, activo por defecto):** `src/asr_cleanup.py` recorta rachas degeneradas de un mismo carácter (ej. `MMMMMM...`) y frases repetidas en bucle (ej. `No, no, no...` x20), preservando siglas, fórmulas y unidades técnicas (`Vbe`, `MOSFET`, `kHz`, `mA`, `dB`, `LM741`, etc.).
- **Manifiesto por clase (`salida_clases/.manifest.json`):** metadatos atómicos por cada clase procesada (motor, modelo, `beam_size`, `batch_size`, `best_of`, duración, tiempos de extracción/motor, `rtf_total`, `rtf_motor`, segmentos, idioma y fecha). Permite que la GUI muestre badges como `✓ small · 0.07x` sin ensuciar los `.txt`.
- **Índice de clases (`salida_clases/transcripts/00_INDICE.md`, `--write-index` / `--no-write-index`, activo por defecto):** tabla Markdown ordenada con cada clase procesada, duración, modelo, motor, RTF y fecha, ideal para subir como fuente índice en NotebookLM.

### Variables de entorno opcionales (`transcribir.cmd` / `transcribir.ps1` / `transcribir.sh`)

```powershell
# Modo CPU Turbo (small + batched 8 + beam 1 + contexto Electrónica)
$env:TRANSCRIBE_MODEL = "small"
$env:TRANSCRIBE_BATCH_SIZE = "8"
$env:TRANSCRIBE_BEAM_SIZE = "1"
$env:TRANSCRIBE_NO_PREV_TEXT = "1"
$env:TRANSCRIBE_USE_DEFAULT_ELECTRONICS_CONTEXT = "1"
.\transcribir.cmd .\clases_drive.zip "Clase 01.mp4"

# Modo GPU AMD Vulkan (auto-preparando Vulkan si falta con TRANSCRIBE_AUTO_SETUP_GPU=1)
$env:TRANSCRIBE_ENGINE = "whisper-cpp-vulkan"
$env:TRANSCRIBE_MODEL = "large-v3-turbo-q5_0"
$env:TRANSCRIBE_AUTO_SETUP_GPU = "1"
.\transcribir.cmd .\clases_drive.zip "Clase 01.mp4"
```

Variables soportadas: `TRANSCRIBE_ENGINE`, `TRANSCRIBE_DEVICE`, `TRANSCRIBE_COMPUTE_TYPE`, `TRANSCRIBE_MODEL`, `TRANSCRIBE_BATCH_SIZE`, `TRANSCRIBE_BEAM_SIZE`, `TRANSCRIBE_CPU_THREADS`, `TRANSCRIBE_VAD_MIN_SILENCE_MS`, `TRANSCRIBE_VAD_SPEECH_PAD_MS`, `TRANSCRIBE_INITIAL_PROMPT`, `TRANSCRIBE_CONTEXT_NOTE`, `TRANSCRIBE_USE_DEFAULT_ELECTRONICS_CONTEXT=1`, `TRANSCRIBE_NO_CONTEXT_NOTE=1`, `TRANSCRIBE_WHISPER_CPP_BIN`, `TRANSCRIBE_WHISPER_CPP_MODEL`, `TRANSCRIBE_BEST_OF`, `TRANSCRIBE_SUPPRESS_NST` (`0`/`1`), `TRANSCRIBE_VAD` (`0`/`1`), `TRANSCRIBE_VAD_MODEL`, `TRANSCRIBE_NO_FLASH_ATTN` (`0`/`1`), `TRANSCRIBE_DISABLE_COOPMAT` (`0`/`1`), `TRANSCRIBE_DISABLE_F16` (`0`/`1`), `TRANSCRIBE_AUTO_SETUP_GPU=1`, `TRANSCRIBE_SRT=1`, `TRANSCRIBE_KEEP_AUDIO=1`, `TRANSCRIBE_LANG`, `TRANSCRIBE_TIMESTAMP_MODE`, `TRANSCRIBE_TIMESTAMP_INTERVAL`, `TRANSCRIBE_OUTPUT_DIR`, `TRANSCRIBE_NO_PREV_TEXT=1`.

## Logs y diagnóstico (watchdog `faulthandler`)

- Todas las ejecuciones guardan un registro con flush inmediato en **`salida_clases/logs/run_YYYYMMDD_HHMMSS[_<pid>].log`** (podés abrir la carpeta directo con el botón **Abrir logs** de la GUI).
- El log incluye el comando exacto ejecutado, cambios de etapa, `stderr` de `ffmpeg` / `whisper-cli.exe`, eventos de fallback/`[SKIP]`, métricas RTF/ETA, heartbeats cada `15 s` y tracebacks completos ante errores o al pulsar **Detener**.
- En CLI podés personalizar el log y el watchdog con:
  - `--log-file <ruta>`: fuerza un archivo de log específico.
  - `--watchdog-seconds <N>`: intervalo de volcado automático de `faulthandler` si un paso queda colgado (default `90`; `0` lo desactiva).

## Requisitos previos (Windows)

1. **`ffmpeg` en el `PATH`:** `winget install Gyan.FFmpeg` (reiniciar terminal).
2. **Python 3.10+:** `.venv` y `requirements.txt` se instalan solos la primera vez al abrir `transcribir_gui.cmd` o `transcribir.cmd`.
3. **(Solo para GPU AMD Vulkan):** driver **AMD Adrenalin** (`vulkan-1.dll`) y **VC++ 2015–2022 Redistributable x64** (`winget install -e --id Microsoft.VCRedist.2015+.x64`).

## Desarrollo, pruebas y CI

El archivo `requirements.txt` mantiene únicamente las dependencias de runtime livianas (`faster-whisper`, `av`, `customtkinter`). Las herramientas de desarrollo (`pytest`, `ruff`) están configuradas en `pyproject.toml` de forma opcional, y la suite oficial corre directamente con `unittest` de la biblioteca estándar (offline, usando mocks, sin descargar modelos ni requerir FFmpeg):

```powershell
# Ejecutar toda la suite de pruebas (sin dependencias extra)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Alternativa con pytest (si está instalado en tu entorno)
.\.venv\Scripts\python.exe -m pytest

# Lint opcional con ruff (configurado en pyproject.toml)
ruff check .

# Compilar todos los módulos Python
.\.venv\Scripts\python.exe -m py_compile main.py gui.py src\*.py ui\*.py tests\*.py
```

En GitHub Actions, `.github/workflows/ci.yml` ejecuta automáticamente en `windows-latest` (`push` y `pull_request` sobre `main`) la compilación `py_compile`, la validación AST de todos los scripts `.ps1`, la compilación de verificación del launcher nativo y toda la suite `unittest`.

## Estructura del proyecto

- `build_exe.ps1` / `launcher/TranscriptorLauncher.cs`: compilan el ejecutable liviano `TranscriptorClases.exe` vía `csc.exe` con icono embebido y opción `-CreateDesktopShortcut`.
- `scripts/generate_icon.ps1` / `assets/app_icon.ico`: generador e icono multi-resolución (`16, 32, 48, 64, 256` px) usado por la ventana GUI (`AppUserModelID`) y por el launcher `.exe`.
- `transcribir_gui.cmd` / `gui.py`: lanzador de doble clic (también invocado automáticamente por `TranscriptorClases.exe` como fallback de primer inicio si falta `.venv` o `customtkinter`) y entrypoint fino que re-exporta la API pública de `ui/` y lanza la aplicación.
- `ui/`: interfaz gráfica modular en CustomTkinter:
  - `ui/app.py`: `TranscriberApp`, `RunConfig`, presets filtrados por modo, tarjetas plegables, panel Vulkan compacto, protocolo `--gui-events`, Drag & Drop, notificaciones y mini terminal.
  - `ui/video_picker.py`: desplegable multi-select flotante con buscador, botones `Todos` / `Ninguno` / `Solo pendientes`, badges de `.manifest.json` y botón `Abrir .txt`.
  - `ui/config_store.py`: carga/guardado atómico y tolerante a fallos de `config.json` (ignorado en Git).
  - `ui/widgets.py`: helpers visuales (`HoverTooltip`, `WindowsFileDropTarget` vía `WM_DROPFILES`, atenuación de controles).
  - `ui/notifications.py`: sonido nativo (`winsound`) y notificación toast de Windows en segundo plano.
- `setup_gpu_vulkan.ps1`: instalador automático e idempotente de `whisper-cli.exe` + DLLs Vulkan, modelo `ggml-*.bin` y Silero VAD v6.2.0.
- `transcribir.cmd` / `transcribir.ps1` / `transcribir.sh`: lanzadores de consola con auto-setup de `.venv`.
- `main.py`: CLI con `argparse`, `--target-video` / `--target-videos-file`, `--force`, `--clean-asr-loops`, `--write-index`, protocolo `--gui-events`, motores `faster-whisper` y `whisper-cpp-vulkan`, batching, contexto ASR, RTF/ETA y reanudación `[SKIP]`.
- `src/`: núcleo de procesamiento:
  - `src/extractor.py`: extracción a Opus o WAV 16 kHz mono desde `.zip` (`pipe:0` + fallback temporal con normalización de `\`) o videos sueltos.
  - `src/transcriber.py`: `faster-whisper` (secuencial y `BatchedInferencePipeline`), constantes de Electrónica Aplicada y formateo `.txt` / `.srt`.
  - `src/whisper_cpp_backend.py`: backend GPU AMD Vulkan (`whisper-cli.exe`), validación `*.en.bin`, `-bo`, `-sns`, `--vad`, `GGML_VK_DISABLE_F16`, diagnóstico `0xC0000135` y `get_vulkan_setup_status`.
  - `src/manifest.py`: persistencia atómica de `.manifest.json`, badges compactos y generador de `transcripts/00_INDICE.md`.
  - `src/asr_cleanup.py`: post-filtro opcional para eliminar bucles degenerados de ASR sin tocar terminología técnica.
  - `src/run_logger.py`: logger persistente por corrida, heartbeat periódico, watchdog `faulthandler` (con señal `.dump_req` / `.dump_done` compatible con Windows) y lector de pipes `read1(4096)`.
- `tests/`: suite de tests unitarios (`unittest` / `pytest`) cubriendo extractor, backend Vulkan, logger, configuración persistente, manifiesto/`--force`, limpieza ASR/`00_INDICE.md` y UX de la GUI.
- `pyproject.toml`, `.github/workflows/ci.yml`, `LICENSE` (MIT), `THIRD_PARTY_NOTICES.md` y `requirements.txt` (`faster-whisper>=1.1.0`, `av>=11,<19`, `customtkinter>=5.2.2`).

## Licencia, créditos y uso responsable

- **Licencia propia:** el código fuente y scripts de este proyecto se publican bajo licencia **[MIT](LICENSE)** (`Copyright (c) 2026 NicoMatteucci`).
- **Componentes y créditos de terceros:** este proyecto se apoya en herramientas y librerías de código abierto como **`faster-whisper`**, **`whisper.cpp`**, **OpenAI Whisper**, **Silero VAD**, **`CustomTkinter`**, **`CTranslate2`**, **`onnxruntime`**, **`huggingface_hub`**, **`PyAV`** (`av`) y **`FFmpeg`**. Podés consultar el detalle de licencias, fuentes oficiales y notas de redistribución en **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.
- **Sin redistribución de modelos ni binarios externos:** este repositorio contiene únicamente código fuente y scripts de automatización; **no** incluye ni redistribuye entornos virtuales, modelos de IA, binarios compilados de `whisper.cpp`/`FFmpeg` ni material audiovisual de terceros.
- **Uso responsable:** los derechos de propiedad intelectual sobre clases grabadas, charlas o videos de terceros pertenecen a sus respectivos autores e instituciones. Procesá únicamente material propio o para el cual cuentes con autorización de uso.
