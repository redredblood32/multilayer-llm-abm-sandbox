@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not defined LLM_ABM_HOME set "LLM_ABM_HOME=%LOCALAPPDATA%\LLM-ABM"
for %%I in ("%LLM_ABM_HOME%") do set "LLM_ABM_HOME=%%~fI"
set "PYTHONUTF8=1"
set "PYTHONHOME="
set "PYTHONPATH="
set "LLM_ABM_SMOKE="
if /i "%~1"=="--smoke" set "LLM_ABM_SMOKE=1"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -Command ^
  "$ErrorActionPreference='Stop';" ^
  "$pointer=Join-Path $env:LLM_ABM_HOME 'current.txt';" ^
  "if (!(Test-Path -LiteralPath $pointer)) { throw 'Run Install.cmd first.' };" ^
  "$name=[IO.File]::ReadAllText($pointer).Trim();" ^
  "if ($name -cnotmatch '^build-[a-z0-9_]+$') { throw 'Run Install.cmd to repair the installation.' };" ^
  "$build=Join-Path $env:LLM_ABM_HOME $name;" ^
  "$python=Join-Path $build 'environments\sim\Scripts\python.exe';" ^
  "$start=Join-Path $build 'app\launcher\start.py';" ^
  "if ($env:LLM_ABM_SMOKE) { & $python -I -X utf8 $start --smoke } else { & $python -I -X utf8 $start };" ^
  "exit $LASTEXITCODE"
if not errorlevel 1 exit /b 0
echo Startup stopped. Check the message above or run Install.cmd again.
if not defined LLM_ABM_SMOKE pause
exit /b 1
