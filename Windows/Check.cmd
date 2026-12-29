@echo off
setlocal EnableExtensions DisableDelayedExpansion
where node.exe >nul 2>nul || (
  echo Install Node.js and open a new window before running the checks.
  exit /b 1
)
pushd "%~dp0.." || exit /b 1
set "LLM_ABM_HOME=%TEMP%\abm-check-%RANDOM%-%RANDOM%"
mkdir "%LLM_ABM_HOME%" || goto failed
echo Checking a temporary installation in "%LLM_ABM_HOME%"
call Windows\Install.cmd --batch
if errorlevel 1 goto failed
set "PYTHONUTF8=1"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command ^
  "$ErrorActionPreference='Stop';" ^
  "$name=[IO.File]::ReadAllText((Join-Path $env:LLM_ABM_HOME 'current.txt')).Trim();" ^
  "if ($name -cnotmatch '^build-[a-z0-9_]+$') { throw 'No verified build.' };" ^
  "$python=Join-Path $env:LLM_ABM_HOME ($name + '\environments\sim\Scripts\python.exe');" ^
  "& $python -I -B -X utf8 tools\check_windows.py; exit $LASTEXITCODE"
if errorlevel 1 goto failed
popd
echo Checks passed. You can remove "%LLM_ABM_HOME%".
exit /b 0
:failed
popd
echo Checks stopped. See the messages above.
exit /b 1
