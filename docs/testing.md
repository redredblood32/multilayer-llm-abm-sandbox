# Testing and package maintenance

Run commands from the repository root. Use a local checkout and an account without production keys. The account needs permission to start and stop child processes.

## Prepare a build

Use a local drive outside cloud storage. Setup needs internet access. Put Node.js on `PATH` for the full run or the Reflection suite. The runner checks for `node` before installing test tools.

### Windows 11 on an x64 PC

Allow at least 10 GB free on a local NTFS drive. Use an account that can create symbolic links for the file safety tests. Some dependencies use long file names. If Windows reports a path length error, use a shorter installation path. Ask your administrator to check the long path setting.

For a full check, open PowerShell in the downloaded folder and run the following command.

```powershell
.\Windows\Check.cmd
```

The check creates a temporary `LLM_ABM_HOME`. It installs the apps twice and checks that the second installation keeps the same build. It checks the data folders, starts and stops all three servers, then prepares and runs all four suites. After the checks finish, you can remove the temporary folder printed at the start.

To run the steps separately, use the following PowerShell commands. The first line creates a separate installation path for this session. Keep this window open.

```powershell
$env:LLM_ABM_HOME = Join-Path $env:TEMP ("abm-" + [guid]::NewGuid().ToString("N"))
.\Windows\Install.cmd --batch
if ($LASTEXITCODE) { throw "Setup stopped." }
$name = (Get-Content -LiteralPath (Join-Path $env:LLM_ABM_HOME "current.txt") -Raw).Trim()
$build = Join-Path $env:LLM_ABM_HOME $name
$python = Join-Path $build "environments\sim\Scripts\python.exe"
& $python -X utf8 tools/run_tests.py --build $build --prepare
```

### Mac with Apple silicon

Allow at least 5 GB free. For a separate installation, first run `export LLM_ABM_HOME="$(mktemp -d)"` in Terminal.

1. Run `macOS/Install.command`. Wait for "Installation complete. Double-click Start." or "Installation verified. Double-click Start."
2. Set the build path in the same Terminal window.

   ```sh
   build="${LLM_ABM_HOME:-$HOME/Library/Application Support/LLM-ABM}/current"
   python="$build/environments/sim/bin/python"
   ```

3. Install the test tools and run all four suites.

   ```sh
   "$python" tools/run_tests.py --build "$build" --prepare
   ```

### Test tools

`--prepare` uses pip to install `requirements/tests.txt` in each selected environment. It needs package access. Repeat this step for a new build. A single suite prepares only its own environment.

These commands use the installed Simulation Python. The runner ignores `LLM_ABM_HOME`, so keep `--build` for custom installations.

## Run offline tests

Keep the shell variables above. Omit the suite name for all four.

In Windows PowerShell, run one of these commands.

```powershell
& $python -X utf8 tools/run_tests.py --build $build
& $python -X utf8 tools/run_tests.py shared --build $build
```

In Terminal on a Mac, use the following commands.

```sh
"$python" tools/run_tests.py --build "$build"
"$python" tools/run_tests.py shared --build "$build"
```

Replace `shared` with the suite you need.

| Suite | What it checks |
|---|---|
| `shared` | Saving files and sharing data between apps |
| `presim` | Creating and saving profiles, pathways and networks |
| `sim` | Importing networks, running simulations and resuming interrupted work |
| `reflection` | Reading saved runs, analysing decisions and exporting results |

The runner uses a temporary copy of the test files. It blocks external connections in the test Python environment. Other programs may still have network access.

### Read the result

Check the status printed for each suite. Any failure gives a nonzero exit status.

- For a missing environment or token cache, rerun installation. For missing pytest, repeat preparation.
- For a worker failure, check process permissions. For missing files or checksum failures, inspect the two inventories below.
- Read each skip reason. Restore any fixture or optional dependency you intended to test and rerun that suite. Missing Node.js stops the run before pytest.
- A pass covers the assertions exercised. Offline tests cannot confirm live responses, availability or rate limits.

## Check startup

Save work and stop runs first. Close the launcher with Enter or Return. This check uses the selected installation's data folder without the test network guard.

On Windows, use the same PowerShell window as for setup.

```powershell
.\Windows\Start.cmd --smoke
```

On a Mac, use Terminal.

```sh
"$python" -I "$build/app/launcher/start.py" --smoke
```

Look for three local addresses. The launcher checks that all three apps respond, then stops them without opening a browser.

"Setup or startup already in progress. Please wait." means the check did not run, even with exit status zero. Wait for the lock to clear and retry.

For an interactive check, open `Windows/Start.cmd` or `macOS/Start.command`. Open each app from the home page. Press Enter or Return in the start window and check that all three servers stop.

Live provider requests can send data off your computer and incur charges. Keep any live checks separate, with explicit credentials and spending limits. See the [worked example](worked-example.md).

## Audit a release

Use a clean checkout. The manifest and audit tools get path names from `git ls-files` but read file contents from disk. Partial staging can produce a manifest that differs from the commit.

On Windows, use `& $python -X utf8 tools/manifest.py` and `& $python -X utf8 tools/check_package.py` for the two Python commands below. The Git commands work on both systems.

1. Inspect `git status`. Stage only reviewed paths with `git add`.
2. Regenerate both inventories.

   ```sh
   "$python" tools/manifest.py
   git add launcher/files.sha256 tools/test-files.txt
   ```

3. Audit the package and review the staged changes.

   ```sh
   "$python" tools/check_package.py
   git status
   git diff
   git diff --cached
   ```

The two inventories list runtime files and test files. Review the changes to both. The audit checks the runtime inventory and flags common secret patterns, personal paths and files that should stay outside the package.

Review the files yourself as well. Test a fresh installation, repeat the installation and run all four suites and both startup checks.
