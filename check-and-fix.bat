@echo off
setlocal EnableExtensions EnableDelayedExpansion

echo ==================================================
echo   OpenWhispr + Desert Ant Labs Voz Health Check
echo ==================================================
echo.

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"

:: 1. Locate OpenWhispr
set "OW_DIR="
if exist "C:\Program Files\OpenWhispr\OpenWhispr.exe" set "OW_DIR=C:\Program Files\OpenWhispr"
if not defined OW_DIR if exist "%LOCALAPPDATA%\Programs\OpenWhispr\OpenWhispr.exe" set "OW_DIR=%LOCALAPPDATA%\Programs\OpenWhispr"

if not defined OW_DIR (
    echo [FAIL] OpenWhispr not found in C:\Program Files\OpenWhispr or %LOCALAPPDATA%\Programs\OpenWhispr.
    echo        Please install OpenWhispr first: https://github.com/OpenWhispr/openwhispr
    exit /b 1
)
echo [OK] OpenWhispr found: "%OW_DIR%"

set "OW_BIN=%OW_DIR%\resources\bin"
set "TARGET_EXE=%OW_BIN%\sherpa-onnx-ws-win32-x64.exe"
set "ORIG_EXE=%OW_BIN%\sherpa-onnx-ws-win32-x64.orig.exe"

:: 2. Locate or download desert-ant-labs/voz onnx-fp16 model
set "VOZ_DIR=%USERPROFILE%\.cache\openwhispr\voz-models\onnx-fp16"
set "VOZ_OK=1"
for %%F in (meta.json vocab.json embedding.f16 mel.onnx decoder.onnx encoder.onnx encoder.weights) do (
    if not exist "%VOZ_DIR%\%%F" set "VOZ_OK=0"
)

if "%VOZ_OK%"=="1" (
    echo [OK] Voz model files found: "%VOZ_DIR%"
) else (
    echo [FIX] Voz model files missing. Downloading from Hugging Face...
    mkdir "%VOZ_DIR%" 2>nul
    for %%F in (meta.json vocab.json embedding.f16 mel.onnx decoder.onnx encoder.onnx encoder.weights) do (
        if not exist "%VOZ_DIR%\%%F" (
            echo       Downloading %%F...
            curl.exe -sSL "https://huggingface.co/desert-ant-labs/voz/resolve/main/onnx-fp16/%%F" -o "%VOZ_DIR%\%%F"
            if errorlevel 1 (
                echo [FAIL] Failed to download %%F.
                exit /b 1
            )
        )
    )
    echo [OK] Voz model downloaded.
)

:: 3. Check if bridge is installed and passes --check
set "NEED_INSTALL=0"
if not exist "%ORIG_EXE%" set "NEED_INSTALL=1"

if "%NEED_INSTALL%"=="0" (
    "%TARGET_EXE%" --check >nul 2>&1
    if errorlevel 1 set "NEED_INSTALL=1"
)

if "%NEED_INSTALL%"=="0" (
    echo [OK] Bridge binary installed and verified:
    "%TARGET_EXE%" --check
    echo.
    echo All checks passed! OpenWhispr is ready to use with desert-ant-labs/voz.
    exit /b 0
)

echo [FIX] Bridge is not installed or failed check. Installing...

:: Find local bridge exe or build it if source is present
set "BRIDGE_EXE=%SCRIPT_DIR%\voz-openwhispr-bridge\target\release\sherpa-onnx-ws-win32-x64.exe"
if not exist "%BRIDGE_EXE%" set "BRIDGE_EXE=%SCRIPT_DIR%\..\voz-openwhispr-bridge\target\release\sherpa-onnx-ws-win32-x64.exe"
if not exist "%BRIDGE_EXE%" set "BRIDGE_EXE=%SCRIPT_DIR%\sherpa-onnx-ws-win32-x64.exe"

if not exist "%BRIDGE_EXE%" (
    if exist "%SCRIPT_DIR%\voz-openwhispr-bridge\Cargo.toml" (
        echo [FIX] Building bridge from source with cargo...
        cargo build --release --manifest-path "%SCRIPT_DIR%\voz-openwhispr-bridge\Cargo.toml"
        if errorlevel 1 (
            echo [FAIL] Cargo build failed.
            exit /b 1
        )
        set "BRIDGE_EXE=%SCRIPT_DIR%\voz-openwhispr-bridge\target\release\sherpa-onnx-ws-win32-x64.exe"
    ) else (
        echo [FAIL] Could not find sherpa-onnx-ws-win32-x64.exe to install.
        exit /b 1
    )
)

:: Check for admin rights; elevate if needed
net session >nul 2>&1
if errorlevel 1 (
    echo [INFO] Requesting Administrator privileges to update "%OW_BIN%"...
    powershell -NoProfile -Command "Start-Process -FilePath 'cmd.exe' -ArgumentList '/c','\"%~f0\"' -Verb RunAs -Wait"
    exit /b %ERRORLEVEL%
)

taskkill /F /IM OpenWhispr.exe /IM sherpa-onnx-ws-win32-x64.exe >nul 2>&1
if exist "%TARGET_EXE%" if not exist "%ORIG_EXE%" (
    move "%TARGET_EXE%" "%ORIG_EXE%" >nul
    if errorlevel 1 (
        echo [FAIL] Could not back up original binary.
        exit /b 1
    )
    echo [OK] Backed up original binary to "%ORIG_EXE%"
)

copy /Y "%BRIDGE_EXE%" "%TARGET_EXE%" >nul
if errorlevel 1 (
    echo [FAIL] Failed to copy bridge binary into "%OW_BIN%".
    exit /b 1
)

"%TARGET_EXE%" --check
if errorlevel 1 (
    echo [FAIL] Bridge --check failed after install.
    exit /b 1
)

echo.
echo [OK] Fixed and verified! Launch OpenWhispr and select Parakeet TDT 0.6B.
exit /b 0
