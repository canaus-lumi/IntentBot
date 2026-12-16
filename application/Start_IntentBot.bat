@echo off
setlocal
cd /d "%~dp0.."
set "PYTHONUTF8=1"
set "UV_CACHE_DIR=%CD%\.intentbot\cache"
set "UV_PYTHON_INSTALL_DIR=%CD%\.intentbot\python"
set "UV_HTTP_TIMEOUT=180"
set "UV_LINK_MODE=hardlink"
set "TEMP=%CD%\.intentbot\temp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist "%TEMP%" goto fail
set "UV=.intentbot\uv.exe"
if exist "%UV%" goto setup
echo [1/4] Preparing the private Python installer from PyPI...
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; $zip='.intentbot\uv.zip'; Invoke-WebRequest -UseBasicParsing 'https://files.pythonhosted.org/packages/aa/87/8dadfe03944a4a493cd58b6f4f13e5181069a0048aeb2fae7da2c587a542/uv-0.11.1-py3-none-win_amd64.whl' -OutFile $zip; if([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([IO.File]::ReadAllBytes($zip))).Replace('-','') -ne 'd6a1c4cdb1064e9ceaa59e89a7489dd196222a0b90cfb77ca37a909b5e024ea0'){throw 'Installer checksum mismatch'}; Add-Type -AssemblyName System.IO.Compression.FileSystem; $a=[IO.Compression.ZipFile]::OpenRead($zip); try {foreach($e in $a.Entries){if($e.Name -eq 'uv.exe'){[IO.Compression.ZipFileExtensions]::ExtractToFile($e,'.intentbot\uv.exe',$true)}}} finally {$a.Dispose()}"
if errorlevel 1 goto fail
:setup
echo [2/4] Checking Python and packages. First launch can take several minutes.
set "PY=.intentbot\env\Scripts\python.exe"
if exist "%PY%" goto packages
"%UV%" venv --python 3.14 .intentbot\env
if errorlevel 1 goto fail
:packages
if not exist .intentbot\installed.txt goto install
fc /b application\requirements.txt .intentbot\installed.txt >nul
if not errorlevel 1 goto run
:install
"%UV%" pip install --python "%PY%" -r application\requirements.txt
if errorlevel 1 goto fail
copy /y application\requirements.txt .intentbot\installed.txt >nul
:run
"%PY%" application\launch_intentbot.py %*
if errorlevel 1 goto fail
exit /b 0
:fail
echo Setup failed. Check free space and network access, then retry.
pause
exit /b 1
