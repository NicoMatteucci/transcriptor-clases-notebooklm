<#
.SYNOPSIS
    Compila el ejecutable liviano TranscriptorClases.exe con icono embebido usando csc.exe.
.DESCRIPTION
    Compila launcher\TranscriptorLauncher.cs mediante el compilador C# integrado de
    .NET Framework 4.x (sin instalar Visual Studio ni SDKs externos), embebiendo
    assets\app_icon.ico. Opcionalmente regenera el icono y/o crea un acceso directo
    en el Escritorio.
.PARAMETER CreateDesktopShortcut
    Crea un acceso directo 'Transcriptor de Clases.lnk' en el Escritorio del usuario.
.PARAMETER RegenerateIcon
    Fuerza la regeneracion de assets\app_icon.ico ejecutando scripts\generate_icon.ps1.
.PARAMETER OutputName
    Nombre del ejecutable de salida en la raiz del proyecto (default: TranscriptorClases.exe).
#>
[CmdletBinding()]
param(
    [switch]$CreateDesktopShortcut,
    [switch]$RegenerateIcon,
    [string]$OutputName = "TranscriptorClases.exe"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectDir = $PSScriptRoot
$SourceCs = Join-Path $ProjectDir "launcher\TranscriptorLauncher.cs"
$IconScript = Join-Path $ProjectDir "scripts\generate_icon.ps1"
$IconPath = Join-Path $ProjectDir "assets\app_icon.ico"
$OutputExe = Join-Path $ProjectDir $OutputName

if (-not (Test-Path -LiteralPath $SourceCs)) {
    [Console]::Error.WriteLine("[ERROR] No se encontro el codigo fuente: $SourceCs")
    exit 1
}

if ($RegenerateIcon -or -not (Test-Path -LiteralPath $IconPath)) {
    if (-not (Test-Path -LiteralPath $IconScript)) {
        [Console]::Error.WriteLine("[ERROR] Falta $IconPath y tampoco se encontro $IconScript")
        exit 1
    }
    Write-Output "[BUILD] Generando icono multi-resolucion..."
    & $IconScript -OutputPath $IconPath
    if ($LASTEXITCODE -ne 0) {
        [Console]::Error.WriteLine("[ERROR] Fallo la generacion de assets\app_icon.ico.")
        exit 1
    }
}

function Find-CscCompiler {
    $candidates = @(
        (Join-Path $env:WINDIR "Microsoft.NET\Framework64\v4.0.30319\csc.exe"),
        (Join-Path $env:WINDIR "Microsoft.NET\Framework\v4.0.30319\csc.exe")
    )
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            return $candidate
        }
    }
    $fromPath = Get-Command "csc.exe" -ErrorAction SilentlyContinue
    if ($null -ne $fromPath) {
        return $fromPath.Source
    }
    return $null
}

$CscExe = Find-CscCompiler
if ([string]::IsNullOrWhiteSpace($CscExe)) {
    [Console]::Error.WriteLine("[ERROR] No se encontro csc.exe (.NET Framework 4.x) en el sistema.")
    exit 1
}

$TempExe = "$OutputExe.tmp"
if (Test-Path -LiteralPath $TempExe) {
    Remove-Item -LiteralPath $TempExe -Force -ErrorAction SilentlyContinue
}

Write-Output "[BUILD] Compilador : $CscExe"
Write-Output "[BUILD] Fuente     : $SourceCs"
Write-Output "[BUILD] Icono      : $IconPath"

$cscArgs = @(
    "/nologo",
    "/target:winexe",
    "/optimize+",
    "/utf8output",
    "/win32icon:$IconPath",
    "/reference:System.dll",
    "/reference:System.Windows.Forms.dll",
    "/out:$TempExe",
    $SourceCs
)

$ErrorActionPreference = "Continue"
& $CscExe @cscArgs
$cscExit = $LASTEXITCODE
$ErrorActionPreference = "Stop"

if ($cscExit -ne 0 -or -not (Test-Path -LiteralPath $TempExe)) {
    if (Test-Path -LiteralPath $TempExe) {
        Remove-Item -LiteralPath $TempExe -Force -ErrorAction SilentlyContinue
    }
    [Console]::Error.WriteLine("[ERROR] csc.exe fallo con codigo $cscExit.")
    exit 1
}

Move-Item -LiteralPath $TempExe -Destination $OutputExe -Force
$exeSizeKb = [Math]::Round(((Get-Item -LiteralPath $OutputExe).Length / 1024.0), 1)
Write-Output "[BUILD] OK: $OutputExe ($exeSizeKb KB)"

if ($CreateDesktopShortcut) {
    $desktopDir = [Environment]::GetFolderPath("Desktop")
    if ([string]::IsNullOrWhiteSpace($desktopDir) -or -not (Test-Path -LiteralPath $desktopDir)) {
        [Console]::Error.WriteLine("[WARN] No se pudo localizar la carpeta Escritorio para crear el acceso directo.")
    } else {
        $shortcutPath = Join-Path $desktopDir "Transcriptor de Clases.lnk"
        $shell = New-Object -ComObject WScript.Shell
        $shortcut = $shell.CreateShortcut($shortcutPath)
        $shortcut.TargetPath = $OutputExe
        $shortcut.WorkingDirectory = $ProjectDir
        $shortcut.IconLocation = "$IconPath,0"
        $shortcut.Description = "Transcriptor de Clases -> NotebookLM"
        $shortcut.Save()
        Write-Output "[BUILD] Acceso directo creado: $shortcutPath"
    }
}
