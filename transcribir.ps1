$ErrorActionPreference = "Stop"

function Show-Usage {
    Write-Host "Uso: .\transcribir.cmd <ruta_al_zip_o_video> [nombre_exacto_video.mp4]"
    Write-Host "  1 video (ZIP): .\transcribir.cmd .\clases.zip `"Clase 01.mp4`""
    Write-Host "  Lote (ZIP)   : .\transcribir.cmd .\clases.zip"
    Write-Host "  Video suelto : .\transcribir.cmd .\clase.mp4  (alternativa GUI: .\transcribir_gui.cmd)"
    Write-Host "Perfil CPU fijo (i9-10850KF): faster-whisper cpu/int8, 10 hilos, 1 worker, beam 2, bloques 60s."
    Write-Host "Opcionales: TRANSCRIBE_ENGINE, TRANSCRIBE_MODEL, TRANSCRIBE_BATCH_SIZE, TRANSCRIBE_BEAM_SIZE, TRANSCRIBE_AUTO_SETUP_GPU=1."
}

function Test-EnvFlag([string]$Value) {
    if ([string]::IsNullOrWhiteSpace($Value)) { return $false }
    return $Value.Trim().ToLowerInvariant() -in @("1", "true", "yes", "si", "on")
}

function Test-EnvFalse([string]$Value) {
    if ([string]::IsNullOrWhiteSpace($Value)) { return $false }
    return $Value.Trim().ToLowerInvariant() -in @("0", "false", "no", "off")
}

function Find-SystemPython {
    $Candidates = @(
        @{ Exe = "python"; Args = @() },
        @{ Exe = "py";     Args = @("-3") }
    )
    $PrevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        foreach ($Candidate in $Candidates) {
            if (-not (Get-Command $Candidate.Exe -ErrorAction SilentlyContinue)) {
                continue
            }
            $CheckArgs = @($Candidate.Args) + @("-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)")
            & $Candidate.Exe @CheckArgs 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) {
                return $Candidate
            }
        }
    } finally {
        $ErrorActionPreference = $PrevPref
    }
    return $null
}

function Remove-IncompleteVenv([string]$VenvPath) {
    if (Test-Path -LiteralPath $VenvPath) {
        Write-Host "[SETUP] Limpiando entorno virtual incompleto..."
        Remove-Item -LiteralPath $VenvPath -Recurse -Force -ErrorAction SilentlyContinue
        if (Test-Path -LiteralPath $VenvPath) {
            [Console]::Error.WriteLine("[WARN] No se pudo borrar completamente '$VenvPath'. Borralo manualmente antes de reintentar.")
        }
    }
}

function Initialize-Venv([string]$VenvDir, [string]$VenvPython, [string]$RequirementsFile) {
    if (-not (Test-Path -LiteralPath $RequirementsFile)) {
        [Console]::Error.WriteLine("[ERROR] No se encontro '$RequirementsFile' para instalar dependencias.")
        exit 1
    }

    $SystemPy = Find-SystemPython
    if ($null -eq $SystemPy) {
        [Console]::Error.WriteLine("[ERROR] No se encontro Python 3.10+ en el sistema (se probo 'python' y 'py -3'). Instalalo desde https://www.python.org/downloads/ o con 'winget install Python.Python.3.12' y reinicia la terminal.")
        exit 1
    }

    Write-Host "[SETUP] Preparando entorno virtual por primera vez..."

    if (Test-Path -LiteralPath $VenvDir) {
        Remove-IncompleteVenv $VenvDir
    }

    $PrevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $SetupCompleted = $false
    try {
        Write-Host "[SETUP] Creando .venv..."
        $VenvArgs = @($SystemPy.Args) + @("-m", "venv", $VenvDir)
        & $SystemPy.Exe @VenvArgs
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $VenvPython)) {
            [Console]::Error.WriteLine("[ERROR] Fallo la creacion del entorno virtual (.venv).")
            exit 1
        }

        Write-Host "[SETUP] Actualizando pip..."
        & $VenvPython -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) {
            [Console]::Error.WriteLine("[ERROR] Fallo la actualizacion de pip dentro de .venv.")
            exit 1
        }

        Write-Host "[SETUP] Instalando dependencias desde requirements.txt (puede demorar unos minutos la primera vez)..."
        & $VenvPython -m pip install -r $RequirementsFile
        if ($LASTEXITCODE -ne 0) {
            [Console]::Error.WriteLine("[ERROR] Fallo la instalacion de requirements.txt. Verifica tu conexion a internet y reintenta.")
            exit 1
        }

        $SetupCompleted = $true
        Write-Host "[SETUP] Entorno virtual listo."
    } finally {
        if (-not $SetupCompleted) {
            Remove-IncompleteVenv $VenvDir
        }
        $ErrorActionPreference = $PrevPref
    }
}

if ($args.Count -eq 0) {
    Show-Usage
    exit 1
}

$FirstArg = [string]$args[0]
if ($FirstArg -in @("-h", "--help", "-?", "/?", "/h")) {
    Show-Usage
    exit 0
}

if ($args.Count -gt 2) {
    [Console]::Error.WriteLine("[ERROR] Se recibieron demasiados argumentos ($($args.Count)). Si la ruta o el nombre del video tienen espacios, encerralos entre comillas dobles (`"...`").")
    Show-Usage
    exit 1
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$MainPy = Join-Path $ScriptDir "main.py"
$VenvDir = Join-Path $ScriptDir ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$RequirementsFile = Join-Path $ScriptDir "requirements.txt"

if (-not (Get-Command "ffmpeg" -ErrorAction SilentlyContinue)) {
    [Console]::Error.WriteLine("[ERROR] No se encontro 'ffmpeg' en el PATH. Instalalo con: winget install Gyan.FFmpeg y reinicia la terminal.")
    exit 1
}

$InputPath = $FirstArg
if (-not (Test-Path -LiteralPath $InputPath)) {
    [Console]::Error.WriteLine("[ERROR] No existe la ruta indicada: '$InputPath'")
    exit 1
}

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

if (-not (Test-Path -LiteralPath $VenvPython)) {
    Initialize-Venv -VenvDir $VenvDir -VenvPython $VenvPython -RequirementsFile $RequirementsFile
}

$Engine = if ($env:TRANSCRIBE_ENGINE) { $env:TRANSCRIBE_ENGINE } else { "faster-whisper" }
$Device = if ($env:TRANSCRIBE_DEVICE) { $env:TRANSCRIBE_DEVICE } else { "cpu" }
$ComputeType = if ($env:TRANSCRIBE_COMPUTE_TYPE) { $env:TRANSCRIBE_COMPUTE_TYPE } else { "int8" }
$DefaultThreads = if ($Engine -eq "whisper-cpp-vulkan") { "6" } else { "10" }
$DefaultBeam = if ($Engine -eq "whisper-cpp-vulkan") { "1" } else { "2" }
$CpuThreads = if ($env:TRANSCRIBE_CPU_THREADS) { $env:TRANSCRIBE_CPU_THREADS } else { $DefaultThreads }
$BeamSize = if ($env:TRANSCRIBE_BEAM_SIZE) { $env:TRANSCRIBE_BEAM_SIZE } else { $DefaultBeam }
$TimestampMode = if ($env:TRANSCRIBE_TIMESTAMP_MODE) { $env:TRANSCRIBE_TIMESTAMP_MODE } else { "block" }
$TimestampInterval = if ($env:TRANSCRIBE_TIMESTAMP_INTERVAL) { $env:TRANSCRIBE_TIMESTAMP_INTERVAL } else { "60" }

if ($Engine -eq "whisper-cpp-vulkan" -and [string]::IsNullOrWhiteSpace($env:TRANSCRIBE_WHISPER_CPP_BIN)) {
    $VkCli = Join-Path $ScriptDir "tools\whisper_cpp\whisper-cli.exe"
    $VkDll = Join-Path $ScriptDir "tools\whisper_cpp\ggml-vulkan.dll"
    if (-not (Test-Path -LiteralPath $VkCli) -or -not (Test-Path -LiteralPath $VkDll)) {
        $SetupModel = if ($env:TRANSCRIBE_MODEL) { $env:TRANSCRIBE_MODEL } else { "large-v3-turbo-q5_0" }
        if (Test-EnvFlag $env:TRANSCRIBE_AUTO_SETUP_GPU) {
            $SetupPs1 = Join-Path $ScriptDir "setup_gpu_vulkan.ps1"
            $PrevPref = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                & powershell -NoProfile -ExecutionPolicy Bypass -File $SetupPs1 -Model $SetupModel
                if ($LASTEXITCODE -ne 0) {
                    exit $LASTEXITCODE
                }
            } finally {
                $ErrorActionPreference = $PrevPref
            }
        } else {
            [Console]::Error.WriteLine("[ERROR] Faltan 'tools\whisper_cpp\whisper-cli.exe' o 'ggml-vulkan.dll' para GPU AMD Vulkan.")
            [Console]::Error.WriteLine("Ejecuta primero: .\setup_gpu_vulkan.ps1 -Model $SetupModel")
            [Console]::Error.WriteLine("(o defini `$env:TRANSCRIBE_AUTO_SETUP_GPU = '1' para prepararlo automaticamente).")
            exit 1
        }
    }
}

$CliArgs = @(
    $MainPy,
    $InputPath,
    "--engine", $Engine,
    "--device", $Device,
    "--compute-type", $ComputeType,
    "--cpu-threads", $CpuThreads,
    "--num-workers", "1",
    "--beam-size", $BeamSize,
    "--timestamp-mode", $TimestampMode,
    "--timestamp-interval", $TimestampInterval
)

if ($args.Count -eq 2 -and -not [string]::IsNullOrWhiteSpace([string]$args[1])) {
    $CliArgs += @("--target-video", [string]$args[1])
}

if ($env:TRANSCRIBE_MODEL) {
    $CliArgs += @("--model", $env:TRANSCRIBE_MODEL)
}

if ($env:TRANSCRIBE_BATCH_SIZE) {
    $CliArgs += @("--batch-size", $env:TRANSCRIBE_BATCH_SIZE)
}

if ($env:TRANSCRIBE_VAD_MIN_SILENCE_MS) {
    $CliArgs += @("--vad-min-silence-ms", $env:TRANSCRIBE_VAD_MIN_SILENCE_MS)
}

if ($env:TRANSCRIBE_VAD_SPEECH_PAD_MS) {
    $CliArgs += @("--vad-speech-pad-ms", $env:TRANSCRIBE_VAD_SPEECH_PAD_MS)
}

if ($env:TRANSCRIBE_INITIAL_PROMPT) {
    $CliArgs += @("--initial-prompt", $env:TRANSCRIBE_INITIAL_PROMPT)
}

if ($env:TRANSCRIBE_CONTEXT_NOTE) {
    $CliArgs += @("--context-note", $env:TRANSCRIBE_CONTEXT_NOTE)
}

if (Test-EnvFlag $env:TRANSCRIBE_USE_DEFAULT_ELECTRONICS_CONTEXT) {
    $CliArgs += "--use-default-electronics-context"
}

if (Test-EnvFlag $env:TRANSCRIBE_NO_CONTEXT_NOTE) {
    $CliArgs += "--no-context-note"
}

if ($env:TRANSCRIBE_WHISPER_CPP_BIN) {
    $CliArgs += @("--whisper-cpp-bin", $env:TRANSCRIBE_WHISPER_CPP_BIN)
}

if ($env:TRANSCRIBE_WHISPER_CPP_MODEL) {
    $CliArgs += @("--whisper-cpp-model", $env:TRANSCRIBE_WHISPER_CPP_MODEL)
}

if ($env:TRANSCRIBE_BEST_OF) {
    $CliArgs += @("--whisper-cpp-best-of", $env:TRANSCRIBE_BEST_OF)
}

if ($env:TRANSCRIBE_VAD_MODEL) {
    $CliArgs += @("--whisper-cpp-vad-model", $env:TRANSCRIBE_VAD_MODEL)
}

if (Test-EnvFlag $env:TRANSCRIBE_NO_FLASH_ATTN) {
    $CliArgs += "--whisper-cpp-no-flash-attn"
} elseif (Test-EnvFalse $env:TRANSCRIBE_NO_FLASH_ATTN) {
    $CliArgs += "--no-whisper-cpp-no-flash-attn"
}

if (Test-EnvFlag $env:TRANSCRIBE_DISABLE_COOPMAT) {
    $CliArgs += "--whisper-cpp-disable-coopmat"
} elseif (Test-EnvFalse $env:TRANSCRIBE_DISABLE_COOPMAT) {
    $CliArgs += "--no-whisper-cpp-disable-coopmat"
}

if (Test-EnvFlag $env:TRANSCRIBE_DISABLE_F16) {
    $CliArgs += "--whisper-cpp-disable-f16"
} elseif (Test-EnvFalse $env:TRANSCRIBE_DISABLE_F16) {
    $CliArgs += "--no-whisper-cpp-disable-f16"
}

if (Test-EnvFlag $env:TRANSCRIBE_SUPPRESS_NST) {
    $CliArgs += "--whisper-cpp-suppress-nst"
} elseif (Test-EnvFalse $env:TRANSCRIBE_SUPPRESS_NST) {
    $CliArgs += "--no-whisper-cpp-suppress-nst"
}

if (Test-EnvFlag $env:TRANSCRIBE_VAD) {
    $CliArgs += "--whisper-cpp-vad"
} elseif (Test-EnvFalse $env:TRANSCRIBE_VAD) {
    $CliArgs += "--no-whisper-cpp-vad"
}

if ($env:TRANSCRIBE_LANG) {
    $CliArgs += @("--lang", $env:TRANSCRIBE_LANG)
}

if ($env:TRANSCRIBE_OUTPUT_DIR) {
    $CliArgs += @("--output-dir", $env:TRANSCRIBE_OUTPUT_DIR)
}

if (Test-EnvFlag $env:TRANSCRIBE_SRT) {
    $CliArgs += "--srt"
}

if (Test-EnvFlag $env:TRANSCRIBE_KEEP_AUDIO) {
    $CliArgs += "--keep-audio"
}

if (Test-EnvFlag $env:TRANSCRIBE_NO_PREV_TEXT) {
    $CliArgs += "--no-condition-on-previous-text"
}

# Evitar que warnings en stderr (ej. huggingface_hub) aborten el script en PowerShell.
$ErrorActionPreference = "Continue"
& $VenvPython @CliArgs
exit $LASTEXITCODE
