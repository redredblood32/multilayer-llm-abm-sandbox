# Installation

The three apps run on your computer and open in your browser. You can install and open them without a model or an account.

## Before you start

Connect to the internet. Extract the whole download to a local drive outside cloud storage. Keep the folders together.

| Computer | Space to allow for setup |
|---|---|
| Windows 11 on an x64 PC | At least 10 GB free on a local NTFS drive |
| Mac with Apple silicon | At least 5 GB free on a local drive |

Keep at least 256 MB free for Simulation to save recovery files.

For a different installation folder, [choose it before installing](#use-another-installation-folder).

## Windows

1. Open the `Windows` folder in File Explorer.
2. Double-click `Install.cmd`. Wait for "Installation complete. Double-click Start."
3. Press any key to close the installation window.
4. Double-click `Start.cmd`. The home page opens in your browser. Keep the command window open.

Next time, double-click `Start.cmd`.

## Mac

1. Open the `macOS` folder in Finder.
2. Double-click `Install.command`. Wait for "Installation complete. Double-click Start."
3. Press Return to close the installer.
4. Double-click `Start.command`. The home page opens in your browser. Keep the Terminal window open.

Next time, double-click `Start.command`.

## Try the apps without paying

Select "Pre-Simulation" on the home page. Profile Builder opens. Follow [Step 1 of the fictional bushfire example](worked-example.md#step-1-describe-the-households) to set targets for 100 households.

Select "Lock Optimizer Setup". Stop when you see "Locked". You can read the rest of the example without running a model.

Online services may charge from "Review viability rules" onwards. Read [Before you spend money](../README.md#before-you-spend-money) before continuing.

## Close the apps

Closing a browser tab can leave a paid run going.

1. Save your work.
2. Finish or stop all active runs.
3. In the start window, press Enter on Windows or Return on a Mac. This closes all three apps.

## Find your data

Keep keys and run data out of shared storage and the downloaded folder. Use the data folder below to find your saved projects.

| Computer | How to open the default data folder |
|---|---|
| Windows | Paste `%LOCALAPPDATA%\LLM-ABM\data` into the File Explorer address bar and press Enter. |
| Mac | In Finder, choose "Go" then "Go to Folder". Enter `~/Library/Application Support/LLM-ABM/data/` and press Return. |

If you chose another installation folder, open its `data` folder. Changing the installation folder does not move earlier projects.

## If setup stops

| What you see | What to do |
|---|---|
| The browser stays closed. | Copy the address after "Open" in the start window into your browser. Addresses starting with `http://127.0.0.1` open individual apps. |
| The installer asks you to close the launcher. | [Close the apps](#close-the-apps). Wait for any other installation to finish. |
| Windows blocks the installer. | Check that Windows PowerShell and `curl.exe` are available. Ask your administrator for help if the installer remains blocked. |
| Windows reports a path is too long. | Choose a shorter installation path. Ask your administrator to check the long path setting. |
| "Installation verified. Double-click Start." | The existing installation passed its checks. Close the installer and open the start file. |

To retry setup, close the apps first. Check your internet connection, free space and that the whole download is available locally. Run `Install.cmd` on Windows or `Install.command` on a Mac again.

## Use another installation folder

Choose a local folder outside the downloaded folder and cloud storage. The setting `LLM_ABM_HOME` tells both the installer and the launcher where to find the apps and data.

Open PowerShell or Terminal in the extracted folder that contains `README.md`. The examples use a folder named `LLM-ABM-2` in your home folder. Replace that path if needed.

Run the three commands for your computer one at a time. Wait for installation to finish before running the start command. Keep that window open while you work.

### Windows PowerShell

```powershell
$env:LLM_ABM_HOME = Join-Path $HOME "LLM-ABM-2"
.\Windows\Install.cmd
.\Windows\Start.cmd
```

### Mac Terminal

```sh
export LLM_ABM_HOME="$HOME/LLM-ABM-2"
./macOS/Install.command
./macOS/Start.command
```

## Start again in the same folder

The setting lasts until you close the window. Each time you open a new window, repeat the first and third commands with the same path. Double-clicking the start file outside that window normally opens the default installation.

Return to the [guides](../README.md#guides).
