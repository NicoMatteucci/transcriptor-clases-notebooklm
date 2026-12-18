@echo off
setlocal
chcp 65001 >nul

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"

set "SCRIPT_DIR=%~dp0"
set "VENV_DIR=%SCRIPT_DIR%.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "VENV_PYW=%VENV_DIR%\Scripts\pythonw.exe"
set "REQ_FILE=%SCRIPT_DIR%requirements.txt"
set "GUI_PY=%SCRIPT_DIR%gui.py"
set "CREATED_VENV=0"

if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import customtkinter" >nul 2>&1
    if not errorlevel 1 goto :launch_gui
)

echo [SETUP] Preparando entorno virtual e interfaz grafica por primera vez...

if not exist "%REQ_FILE%" (
    echo [ERROR] No se encontro "%REQ_FILE%".
    pause
    exit /b 1
)

if exist "%VENV_PY%" goto :install_deps

set "SYS_PY="
set "SYS_PY_ARG="
python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 (
    set "SYS_PY=python"
) else (
    py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if not errorlevel 1 (
        set "SYS_PY=py"
        set "SYS_PY_ARG=-3"
    )
)

if "%SYS_PY%"=="" (
    echo [ERROR] No se encontro Python 3.10+ instalado en el sistema (se probo 'python' y 'py -3'^).
    echo Instalalo desde https://www.python.org/downloads/ o con: winget install Python.Python.3.12
    pause
    exit /b 1
)

if exist "%VENV_DIR%" (
    echo [SETUP] Limpiando entorno virtual incompleto previo...
    rmdir /s /q "%VENV_DIR%" >nul 2>&1
)

echo [SETUP] Creando .venv...
set "CREATED_VENV=1"
if "%SYS_PY_ARG%"=="" (
    "%SYS_PY%" -m venv "%VENV_DIR%"
) else (
    "%SYS_PY%" %SYS_PY_ARG% -m venv "%VENV_DIR%"
)
if errorlevel 1 goto :setup_failed
if not exist "%VENV_PY%" goto :setup_failed

echo [SETUP] Actualizando pip...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 goto :setup_failed

:install_deps
echo [SETUP] Instalando dependencias desde requirements.txt (puede demorar unos minutos^)...
"%VENV_PY%" -m pip install -r "%REQ_FILE%"
if errorlevel 1 goto :setup_failed

"%VENV_PY%" -c "import customtkinter" >nul 2>&1
if errorlevel 1 goto :setup_failed

echo [SETUP] Entorno listo. Abriendo interfaz grafica...

:launch_gui
if not exist "%VENV_PYW%" (
    echo [ERROR] No se encontro "%VENV_PYW%".
    pause
    exit /b 1
)
start "" "%VENV_PYW%" "%GUI_PY%"
exit /b 0

:setup_failed
echo [ERROR] Fallo la preparacion automatica del entorno para la GUI. Verifica tu conexion a internet y reintenta.
if "%CREATED_VENV%"=="1" (
    if exist "%VENV_DIR%" (
        echo [SETUP] Limpiando entorno virtual incompleto...
        rmdir /s /q "%VENV_DIR%" >nul 2>&1
    )
)
pause
exit /b 1
