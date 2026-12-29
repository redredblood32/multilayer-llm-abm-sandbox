@echo off
setlocal EnableExtensions DisableDelayedExpansion
if /i not "%PROCESSOR_ARCHITECTURE%"=="AMD64" if /i not "%PROCESSOR_ARCHITEW6432%"=="AMD64" (
  echo This installer needs x64 Windows.
  goto failed
)
if not defined LLM_ABM_HOME set "LLM_ABM_HOME=%LOCALAPPDATA%\LLM-ABM"
for %%I in ("%LLM_ABM_HOME%") do set "LLM_ABM_HOME=%%~fI"
set "UV_PYTHON_INSTALL_DIR=%LLM_ABM_HOME%\python"
set "UV_CACHE_DIR=%LLM_ABM_HOME%\cache\uv"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "LLM_ABM_DONE="
set "VIRTUAL_ENV="
set "PYTHONHOME="
set "PYTHONPATH="
set "LLM_ABM_SOURCE=%~dp0.."
set "LLM_ABM_BOOT=%LLM_ABM_HOME%\setup-%RANDOM%-%RANDOM%"
mkdir "%LLM_ABM_BOOT%" || goto failed
echo Preparing Python 3.10 and 3.13. Keep this window open.
set "LLM_ABM_WHEEL=%LLM_ABM_BOOT%\uv.whl"
set "LLM_ABM_UV=%LLM_ABM_BOOT%\uv.exe"
"%SystemRoot%\System32\curl.exe" --fail --location --proto "=https" --retry 2 -o "%LLM_ABM_WHEEL%" "https://files.pythonhosted.org/packages/ac/d8/0b4fdfb56c79a307237295f8a0f7c64a34d5d1e8c090fab0bc1201cab2a8/uv-0.12.15-py3-none-win_amd64.whl" || goto cleanup
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command ^
  "$ErrorActionPreference='Stop';" ^
  "if ((Get-FileHash -LiteralPath $env:LLM_ABM_WHEEL -Algorithm SHA256).Hash -ne '39af7d437b6d1f962f11c0b77f891d302ea675a0ebbcfe9792f633d843740a25') { throw 'Python setup download failed verification.' };" ^
  "Add-Type -AssemblyName System.IO.Compression.FileSystem;" ^
  "$zip=[IO.Compression.ZipFile]::OpenRead($env:LLM_ABM_WHEEL);" ^
  "try { [IO.Compression.ZipFileExtensions]::ExtractToFile($zip.GetEntry('uv-0.12.15.data/scripts/uv.exe'), $env:LLM_ABM_UV) } finally { $zip.Dispose() }"
if errorlevel 1 goto cleanup
"%LLM_ABM_UV%" python install --no-config --no-bin --no-registry 3.10 3.13 || goto cleanup
"%LLM_ABM_UV%" run --no-project --no-config --offline --managed-python --python 3.13 python -I -B -X utf8 "%LLM_ABM_SOURCE%\launcher\install.py"
if errorlevel 1 goto cleanup
set "LLM_ABM_DONE=1"
:cleanup
if exist "%LLM_ABM_WHEEL%" del /q "%LLM_ABM_WHEEL%"
if exist "%LLM_ABM_UV%" del /q "%LLM_ABM_UV%"
rmdir "%LLM_ABM_BOOT%"
if not defined LLM_ABM_DONE goto failed
if /i not "%~1"=="--batch" pause
exit /b 0
:failed
echo Setup stopped. Check your connection, free space and the message above.
if /i not "%~1"=="--batch" pause
exit /b 1
