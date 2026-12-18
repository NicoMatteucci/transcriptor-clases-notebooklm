param(
    [string]$Model = "large-v3-turbo-q5_0",
    [switch]$SkipVad,
    [switch]$ForceBinary,
    [switch]$InstallVCRedist,
    [switch]$AllowEnglishOnly,
    [Alias("h")]
    [switch]$Help
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Show-Usage {
    Write-Host "Uso: .\setup_gpu_vulkan.ps1 [-Model <nombre>] [-SkipVad] [-ForceBinary] [-InstallVCRedist]"
    Write-Host "  Modelos soportados: large-v3-turbo-q5_0 (default), large-v3-turbo, medium-q5_0,"
    Write-Host "                      small-q5_1, small-q8_0, small, base-q5_1, large-v3-q5_0 o ggml-*.bin"
    Write-Host "  -SkipVad          : omite la descarga de models\ggml-silero-v6.2.0.bin"
    Write-Host "  -ForceBinary      : re-descarga whisper-cli.exe y DLLs Vulkan aunque ya existan"
    Write-Host "  -InstallVCRedist  : instala Microsoft VC++ 2015-2022 x64 via winget si falta"
}

if ($Help) {
    Show-Usage
    exit 0
}

function Write-ErrLine([string]$Message) {
    [Console]::Error.WriteLine($Message)
}

function Resolve-GgmlFilename([string]$ModelArg) {
    $Clean = $ModelArg.Trim()
    if ([string]::IsNullOrWhiteSpace($Clean)) {
        return "ggml-large-v3-turbo-q5_0.bin"
    }

    $Lower = $Clean.ToLowerInvariant()
    $Map = @{
        "base-q5_1"           = "ggml-base-q5_1.bin"
        "base"                = "ggml-base.bin"
        "small-q5_1"          = "ggml-small-q5_1.bin"
        "small-q8_0"          = "ggml-small-q8_0.bin"
        "small"               = "ggml-small.bin"
        "medium-q5_0"         = "ggml-medium-q5_0.bin"
        "medium"              = "ggml-medium.bin"
        "large-v3-turbo-q5_0" = "ggml-large-v3-turbo-q5_0.bin"
        "large-v3-turbo-q8_0" = "ggml-large-v3-turbo-q8_0.bin"
        "large-v3-turbo"      = "ggml-large-v3-turbo.bin"
        "large-v3-q5_0"       = "ggml-large-v3-q5_0.bin"
        "large-v3"            = "ggml-large-v3.bin"
    }

    if ($Map.ContainsKey($Lower)) {
        return $Map[$Lower]
    }
    if ($Lower.StartsWith("ggml-") -and $Lower.EndsWith(".bin")) {
        return $Clean
    }
    if ($Lower.EndsWith(".bin")) {
        return "ggml-$Clean"
    }
    return "ggml-$Clean.bin"
}

function Invoke-AtomicDownload {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$Destination,
        [Parameter(Mandatory = $true)][string]$Label
    )

    $DestDir = Split-Path -Parent $Destination
    if (-not (Test-Path -LiteralPath $DestDir)) {
        New-Item -ItemType Directory -Path $DestDir -Force | Out-Null
    }

    $PartPath = "$Destination.part"
    if (Test-Path -LiteralPath $PartPath) {
        Remove-Item -LiteralPath $PartPath -Force -ErrorAction SilentlyContinue
    }

    Write-Host "[DESCARGA] $Label"
    Write-Host "           $Url"

    $PrevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $PrintedProgress = $false
    try {
        $CurlCmd = Get-Command "curl.exe" -ErrorAction SilentlyContinue
        if ($null -ne $CurlCmd) {
            $Psi = New-Object System.Diagnostics.ProcessStartInfo
            $Psi.FileName = $CurlCmd.Source
            $Psi.Arguments = "-fL --retry 3 --retry-delay 2 --silent --show-error -o `"$PartPath`" `"$Url`""
            $Psi.UseShellExecute = $false
            $Psi.CreateNoWindow = $true
            $Psi.RedirectStandardError = $true

            $Proc = New-Object System.Diagnostics.Process
            $Proc.StartInfo = $Psi
            [void]$Proc.Start()
            $StderrTask = $Proc.StandardError.ReadToEndAsync()

            $Watch = [System.Diagnostics.Stopwatch]::StartNew()
            while (-not $Proc.HasExited) {
                Start-Sleep -Milliseconds 900
                if (Test-Path -LiteralPath $PartPath) {
                    $Item = Get-Item -LiteralPath $PartPath -ErrorAction SilentlyContinue
                    if ($null -ne $Item -and $Item.Length -gt 0) {
                        $Mb = [math]::Round($Item.Length / 1MB, 1)
                        $Secs = [int]$Watch.Elapsed.TotalSeconds
                        $ElapsedStr = "{0:00}:{1:00}" -f [math]::Floor($Secs / 60), ($Secs % 60)
                        [Console]::Out.Write("`r[DESCARGA] $Label : $Mb MB descargados ($ElapsedStr)...   ")
                        [Console]::Out.Flush()
                        $PrintedProgress = $true
                    }
                }
            }
            $Proc.WaitForExit()
            $ExitCode = $Proc.ExitCode
            $RawErr = $StderrTask.GetAwaiter().GetResult()
            $Proc.Dispose()

            if ($PrintedProgress) {
                [Console]::Out.WriteLine("")
                [Console]::Out.Flush()
            }
            if ($ExitCode -ne 0) {
                $ErrText = if ($null -ne $RawErr) { $RawErr.Trim() } else { "" }
                $Detail = if ($ErrText) { $ErrText } else { "curl.exe finalizo con codigo $ExitCode" }
                throw $Detail
            }
        } else {
            $PrevProgress = $ProgressPreference
            $ProgressPreference = "SilentlyContinue"
            try {
                Invoke-WebRequest -Uri $Url -OutFile $PartPath -UseBasicParsing -Headers @{ "User-Agent" = "Transcripciones-Setup/1.0" }
            } finally {
                $ProgressPreference = $PrevProgress
            }
        }

        if (-not (Test-Path -LiteralPath $PartPath) -or (Get-Item -LiteralPath $PartPath).Length -le 0) {
            throw "El archivo descargado quedo vacio o inexistente."
        }

        Move-Item -LiteralPath $PartPath -Destination $Destination -Force
        $SizeMb = [math]::Round((Get-Item -LiteralPath $Destination).Length / 1MB, 1)
        Write-Host "[OK] Guardado: $Destination ($SizeMb MB)"
    } catch {
        if ($PrintedProgress) {
            [Console]::Out.WriteLine("")
            [Console]::Out.Flush()
        }
        if (Test-Path -LiteralPath $PartPath) {
            Remove-Item -LiteralPath $PartPath -Force -ErrorAction SilentlyContinue
        }
        throw
    } finally {
        $ErrorActionPreference = $PrevPref
    }
}

function Test-VCRedistInstalled {
    $Sys32 = Join-Path $env:SystemRoot "System32"
    $HasDlls = (Test-Path -LiteralPath (Join-Path $Sys32 "vcruntime140.dll")) -and (Test-Path -LiteralPath (Join-Path $Sys32 "vcruntime140_1.dll"))
    if ($HasDlls) {
        return $true
    }
    try {
        $RegPath = "HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64"
        if (Test-Path -LiteralPath $RegPath) {
            $Prop = Get-ItemProperty -LiteralPath $RegPath -ErrorAction SilentlyContinue
            if ($null -ne $Prop -and $Prop.Installed -eq 1) {
                return $true
            }
        }
    } catch {
    }
    return $false
}

function Find-GithubVulkanAssets {
    param(
        [Parameter(Mandatory = $true)][string]$Repo,
        [int]$PerPage = 10,
        [string]$PreferredName = ""
    )

    $Found = New-Object System.Collections.Generic.List[hashtable]
    $ApiUrl = "https://api.github.com/repos/$Repo/releases?per_page=$PerPage"
    Write-Host "[SETUP] Consultando releases en $Repo..."
    try {
        $Releases = Invoke-RestMethod -Uri $ApiUrl -Headers @{ "User-Agent" = "Transcripciones-Setup/1.0" } -TimeoutSec 20
        foreach ($Rel in @($Releases)) {
            $Assets = @($Rel.assets)
            $Tag = [string]$Rel.tag_name
            $Match = $null
            if (-not [string]::IsNullOrWhiteSpace($PreferredName)) {
                $Match = $Assets | Where-Object { $_.name -eq $PreferredName } | Select-Object -First 1
            }
            if ($null -eq $Match) {
                $Match = $Assets | Where-Object { $_.name -match "vulkan.*\.zip$" } | Select-Object -First 1
            }
            if ($null -ne $Match) {
                $Found.Add(@{
                    Source = "$Repo ($Tag)"
                    Name   = [string]$Match.name
                    Url    = [string]$Match.browser_download_url
                })
                break
            }
        }
        if ($Found.Count -eq 0) {
            Write-Host "[WARN] No se encontro ningun asset '*vulkan*.zip' en las ultimas $PerPage releases de $Repo."
        }
    } catch {
        Write-Host "[WARN] No se pudo consultar la API de $Repo`: $($_.Exception.Message)"
    }
    return ,$Found
}

function Install-VulkanCandidate {
    param(
        [Parameter(Mandatory = $true)][hashtable]$Candidate,
        [Parameter(Mandatory = $true)][string]$ToolsDir
    )

    $TempRoot = Join-Path $env:TEMP ("whisper_vulkan_setup_" + [guid]::NewGuid().ToString("N"))
    $TempZip = Join-Path $TempRoot $Candidate.Name
    $TempExtract = Join-Path $TempRoot "extracted"

    try {
        New-Item -ItemType Directory -Path $TempRoot -Force | Out-Null
        Invoke-AtomicDownload -Url $Candidate.Url -Destination $TempZip -Label "Binario Vulkan ($($Candidate.Source) - $($Candidate.Name))"

        Write-Host "[SETUP] Extrayendo paquete Vulkan en carpeta temporal..."
        Expand-Archive -LiteralPath $TempZip -DestinationPath $TempExtract -Force

        $FoundCli = Get-ChildItem -Path $TempExtract -Recurse -File -Filter "whisper-cli.exe" | Select-Object -First 1
        $FoundDlls = @(Get-ChildItem -Path $TempExtract -Recurse -File -Filter "*.dll")
        $FoundVulkanDll = $FoundDlls | Where-Object { $_.Name -ieq "ggml-vulkan.dll" } | Select-Object -First 1

        if ($null -eq $FoundCli -or $null -eq $FoundVulkanDll) {
            Write-Host "[WARN] El paquete '$($Candidate.Name)' de $($Candidate.Source) no contiene 'whisper-cli.exe' + 'ggml-vulkan.dll'; probando siguiente fuente..."
            return $false
        }

        New-Item -ItemType Directory -Path $ToolsDir -Force | Out-Null
        Copy-Item -LiteralPath $FoundCli.FullName -Destination (Join-Path $ToolsDir "whisper-cli.exe") -Force
        foreach ($Dll in $FoundDlls) {
            Copy-Item -LiteralPath $Dll.FullName -Destination (Join-Path $ToolsDir $Dll.Name) -Force
        }
        Write-Host "[OK] Instalados whisper-cli.exe y $($FoundDlls.Count) DLL(s) desde $($Candidate.Source) en '$ToolsDir'."
        return $true
    } catch {
        Write-Host "[WARN] Fallo la candidata '$($Candidate.Source)' ($($Candidate.Url)): $($_.Exception.Message)"
        return $false
    } finally {
        if (Test-Path -LiteralPath $TempRoot) {
            Remove-Item -LiteralPath $TempRoot -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ToolsDir = Join-Path $ScriptDir "tools\whisper_cpp"
$ModelsDir = Join-Path $ScriptDir "models"
$WhisperCli = Join-Path $ToolsDir "whisper-cli.exe"
$VulkanBackendDll = Join-Path $ToolsDir "ggml-vulkan.dll"

Write-Host "=== Auto-setup GPU AMD (Vulkan) para whisper.cpp ==="

# 1. Chequear runtimes del sistema
$SystemVulkanDll = Join-Path $env:SystemRoot "System32\vulkan-1.dll"
if (-not (Test-Path -LiteralPath $SystemVulkanDll)) {
    Write-ErrLine "[ERROR] No se encontro '$SystemVulkanDll'."
    Write-ErrLine "Instala o actualiza el driver AMD Software: Adrenalin Edition para habilitar Vulkan en Windows."
    exit 1
}
Write-Host "[OK] Runtime Vulkan detectado: $SystemVulkanDll"

$VcOk = Test-VCRedistInstalled
if ($VcOk) {
    Write-Host "[OK] Microsoft Visual C++ 2015-2022 Redistributable (x64) detectado."
} else {
    Write-Host "[WARN] No se detecto Microsoft Visual C++ 2015-2022 Redistributable (x64)."
    Write-Host "       Comando para instalarlo: winget install -e --id Microsoft.VCRedist.2015+.x64"
    if ($InstallVCRedist) {
        $WingetCmd = Get-Command "winget" -ErrorAction SilentlyContinue
        if ($null -eq $WingetCmd) {
            Write-ErrLine "[ERROR] Se pidio -InstallVCRedist pero 'winget' no esta disponible en el PATH."
            exit 1
        }
        Write-Host "[SETUP] Instalando Microsoft Visual C++ 2015-2022 Redistributable (x64)..."
        $PrevPref = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & $WingetCmd.Source install -e --id Microsoft.VCRedist.2015+.x64 --accept-package-agreements --accept-source-agreements
            if ($LASTEXITCODE -ne 0) {
                Write-ErrLine "[ERROR] winget finalizo con codigo $LASTEXITCODE al instalar VC++ Redistributable."
                exit 1
            }
        } finally {
            $ErrorActionPreference = $PrevPref
        }
    }
}

# Validar modelo solicitado (rechazar *.en.bin salvo que se fuerce)
$ModelFilename = Resolve-GgmlFilename $Model
if (-not $AllowEnglishOnly -and $ModelFilename.ToLowerInvariant().EndsWith(".en.bin")) {
    Write-ErrLine "[ERROR] El modelo '$ModelFilename' es solo para ingles (*.en.bin) y en espanol devuelve '[FOREIGN]'."
    Write-ErrLine "Usa un modelo multilingue (ej. large-v3-turbo-q5_0, medium-q5_0, small-q5_1) o pasa -AllowEnglishOnly si realmente queres ingles."
    exit 1
}

# 2. Descargar y extraer binario whisper.cpp Vulkan probando fuentes en cadena
$NeedBinary = $ForceBinary -or (-not (Test-Path -LiteralPath $WhisperCli)) -or (-not (Test-Path -LiteralPath $VulkanBackendDll))
if (-not $NeedBinary) {
    Write-Host "[SKIP] Binario whisper.cpp Vulkan ya presente en '$ToolsDir'."
} else {
    $BinaryInstalled = $false
    $TriedUrls = @{}

    # Fuente 1: eviscerations/whisper-windows-mcp (releases?per_page=20 + URL directa v1.4.0)
    $Source1 = Find-GithubVulkanAssets -Repo "eviscerations/whisper-windows-mcp" -PerPage 20 -PreferredName "whisper-vulkan-win-x64.zip"
    $Source1.Add(@{
        Source = "eviscerations/whisper-windows-mcp (respaldo directo v1.4.0)"
        Name   = "whisper-vulkan-win-x64.zip"
        Url    = "https://github.com/eviscerations/whisper-windows-mcp/releases/download/v1.4.0/whisper-vulkan-win-x64.zip"
    })
    foreach ($Cand in $Source1) {
        if ($TriedUrls.ContainsKey($Cand.Url)) { continue }
        $TriedUrls[$Cand.Url] = $true
        if (Install-VulkanCandidate -Candidate $Cand -ToolsDir $ToolsDir) {
            $BinaryInstalled = $true
            break
        }
    }

    # Fuente 2: jerryshell/whisper.cpp-windows-vulkan-bin (releases?per_page=10)
    if (-not $BinaryInstalled) {
        $Source2 = Find-GithubVulkanAssets -Repo "jerryshell/whisper.cpp-windows-vulkan-bin" -PerPage 10 -PreferredName "whisper.cpp-windows-vulkan.zip"
        foreach ($Cand in $Source2) {
            if ($TriedUrls.ContainsKey($Cand.Url)) { continue }
            $TriedUrls[$Cand.Url] = $true
            if (Install-VulkanCandidate -Candidate $Cand -ToolsDir $ToolsDir) {
                $BinaryInstalled = $true
                break
            }
        }
    }

    # Fuente 3: DomoticX/whisper.cpp-windows-vulkan (releases?per_page=10)
    if (-not $BinaryInstalled) {
        $Source3 = Find-GithubVulkanAssets -Repo "DomoticX/whisper.cpp-windows-vulkan" -PerPage 10
        foreach ($Cand in $Source3) {
            if ($TriedUrls.ContainsKey($Cand.Url)) { continue }
            $TriedUrls[$Cand.Url] = $true
            if (Install-VulkanCandidate -Candidate $Cand -ToolsDir $ToolsDir) {
                $BinaryInstalled = $true
                break
            }
        }
    }

    if (-not $BinaryInstalled) {
        Write-ErrLine "[ERROR] Ninguna de las fuentes comunitarias pudo proporcionar 'whisper-cli.exe' + 'ggml-vulkan.dll'."
        Write-ErrLine "Descargalo manualmente desde alguno de estos repositorios:"
        Write-ErrLine "  - https://github.com/eviscerations/whisper-windows-mcp/releases"
        Write-ErrLine "  - https://github.com/jerryshell/whisper.cpp-windows-vulkan-bin/releases"
        Write-ErrLine "  - https://github.com/DomoticX/whisper.cpp-windows-vulkan/releases"
        Write-ErrLine "y descomprimi whisper-cli.exe junto a todas sus .dll en: $ToolsDir"
        exit 1
    }
}

# Verificar que whisper-cli.exe responda a --help
$PrevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    & $WhisperCli --help 2>&1 | Out-Null
    $CliExit = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $PrevPref
}

if ($CliExit -ne 0) {
    if ($CliExit -eq -1073741515 -or $CliExit -eq 3221225781) {
        Write-ErrLine "[ERROR] whisper-cli.exe fallo por DLL faltante (0xC0000135 / STATUS_DLL_NOT_FOUND)."
        Write-ErrLine "Instala Microsoft Visual C++ 2015-2022 Redistributable x64:"
        Write-ErrLine "  winget install -e --id Microsoft.VCRedist.2015+.x64"
    } else {
        Write-ErrLine "[ERROR] whisper-cli.exe --help finalizo con codigo $CliExit."
    }
    exit 1
}
Write-Host "[OK] Verificado: whisper-cli.exe --help responde correctamente."

# 3. Descargar modelo ggml-*.bin
$ModelDest = Join-Path $ModelsDir $ModelFilename
if ((Test-Path -LiteralPath $ModelDest) -and (Get-Item -LiteralPath $ModelDest).Length -gt 0) {
    $ModelMb = [math]::Round((Get-Item -LiteralPath $ModelDest).Length / 1MB, 1)
    Write-Host "[SKIP] Modelo ya presente: $ModelDest ($ModelMb MB)"
} else {
    $ModelUrl = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/$ModelFilename"
    try {
        Invoke-AtomicDownload -Url $ModelUrl -Destination $ModelDest -Label "Modelo ggml ($ModelFilename)"
    } catch {
        Write-ErrLine "[ERROR] No se pudo descargar '$ModelFilename' desde Hugging Face: $($_.Exception.Message)"
        Write-ErrLine "Verifica el nombre del modelo en: https://huggingface.co/ggerganov/whisper.cpp/tree/main"
        exit 1
    }
}

# 4. Descargar Silero VAD (salvo -SkipVad)
$VadFilename = "ggml-silero-v6.2.0.bin"
$VadDest = Join-Path $ModelsDir $VadFilename
if ($SkipVad) {
    Write-Host "[SKIP] Silero VAD omitido por -SkipVad."
} elseif ((Test-Path -LiteralPath $VadDest) -and (Get-Item -LiteralPath $VadDest).Length -gt 0) {
    $VadMb = [math]::Round((Get-Item -LiteralPath $VadDest).Length / 1MB, 2)
    Write-Host "[SKIP] Silero VAD ya presente: $VadDest ($VadMb MB)"
} else {
    $VadUrl = "https://huggingface.co/ggml-org/whisper-vad/resolve/main/$VadFilename"
    try {
        Invoke-AtomicDownload -Url $VadUrl -Destination $VadDest -Label "Modelo Silero VAD ($VadFilename)"
    } catch {
        Write-ErrLine "[ERROR] No se pudo descargar Silero VAD: $($_.Exception.Message)"
        Write-ErrLine "Podes reintentar o ejecutar con -SkipVad si no queres VAD en whisper.cpp."
        exit 1
    }
}

# 5. Resumen final
$DllCount = (Get-ChildItem -Path $ToolsDir -File -Filter "*.dll" -ErrorAction SilentlyContinue | Measure-Object).Count
Write-Host ""
Write-Host "=== Setup GPU AMD (Vulkan) completado ==="
Write-Host "Binario    : $WhisperCli ($DllCount DLLs en tools\whisper_cpp\)"
Write-Host "Modelo ggml: $ModelDest"
if ($SkipVad) {
    Write-Host "Silero VAD : omitido (-SkipVad)"
} else {
    Write-Host "Silero VAD : $VadDest"
}
Write-Host ""
Write-Host "[TIP AMD Windows] Si whisper-cli.exe se cierra inesperadamente, cerra overlays (ej. FPS Monitor / RivaTuner)"
Write-Host "                  o activa 'Estable (Safe Mode)' / --whisper-cpp-disable-f16."
exit 0
