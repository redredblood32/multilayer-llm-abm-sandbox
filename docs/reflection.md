# Reflection Engine user guide

Use Reflection Engine to compare the reasons Agents give for their decisions and export the supporting records to Excel.

The fictional [worked example](worked-example.md) asks how a household without a car managed to leave after a bushfire warning.

Follow one household near bushland, its neighbour with a car and another household away from bushland. Check whether the neighbour offered a lift and whether the first household mentioned it. Your simulation may tell a different story.

## Before you start

You need the Reflection file from a finished [Simulation Engine run](../sim/docs/user_manual/simulation_engine.md). Its name looks like `reflection_signals_simulation_engine_<run_id>.json`. JSON is a file format the two tools use to share results.

The first run uses a language model, an AI service that reads answers and groups similar reasons into themes. The steps below use "OpenRouter". You need an API key, a private password for that service. You can also use a local model with "Ollama".

Opening a file, saving settings and reading saved results are free. An online service receives your analysis requests and may charge for them.

## Analyse your first run

### Step 1. Open the simulation file

1. If the software is closed, double-click `Windows/Start.cmd` on Windows or `macOS/Start.command` on a Mac. Keep the start window open.
2. On the home page, select "Reflection". The "Start Reflection" page opens.

   If you already analysed the run, find it under "Saved measurements" or "Completed reflections". Select "Open dashboard" and go to Step 4. You do not need to upload the file again.

3. Under "1. Upload simulation results", leave "Input source" set to "Upload JSON". For files over 200 MB, use [Import a large file](#import-a-large-file).

   ![Arrows mark "Upload JSON" and "Upload" under "Simulation results file".](images/reflection/upload-results.png)

4. Under "Simulation results file", choose the Reflection file. "Agent types found" shows how many responses were completed.
5. Check the counts for "need review" and "failed" if they appear. Some tasks need no answer. Leave those out of your failure count.

Under "2. Analyses", make sure "Run thematic analysis" is ticked.

### Step 2. Save both model settings

Find "3. Reflection LLM settings". LLM means large language model. "Response Analysis" finds reasons in each answer. "Theme Grouping" brings similar reasons together.

Refreshing the page before launch can clear your file selection and model settings. Your API key stays saved on this computer.

On "Response Analysis", follow these steps.

1. Under "Provider", choose "OpenRouter".
2. Paste your key into "OpenRouter API key". Look for "API key saved". Skip this step if you see "Saved key in use".
3. Select "Confirm provider". The "Model" menu appears.

   ![On "Response Analysis", the arrows point to "OpenRouter" and "Confirm provider".](images/reflection/confirm-provider.png)

4. Choose a model your account can use. Leave the other settings as they are.
5. Select "Save model settings". Look for "Model settings saved".

   ![The arrows mark one example in the "Model" menu and the "Save model settings" button.](images/reflection/save-model.png)

Repeat these steps on "Theme Grouping". Choose "OpenRouter" or "Ollama" here. Direct "OpenAI" works for "Response Analysis" but cannot complete theme grouping.

![The "Theme Grouping" tab has its own "Confirm provider" button.](images/reflection/theme-grouping.png)

Leave "Labelling codebook (optional)" empty for your first run.

### Step 3. Start the analysis

With an online provider, charges can begin at the next step. They include comparing themes as well as reading answers.

1. Select "Run selected analyses". You should see "Analysis running". If the file and settings match an unfinished analysis, Reflection can resume it.

   ![Arrows mark "Model settings saved" and "Run selected analyses". The optional codebook is empty.](images/reflection/run-analyses.png)

2. Wait for "Reflection Dashboard" to open. You can also find the result under "Saved measurements" on "Start Reflection".

Closing the browser tab leaves the analysis running and charges may continue. To stop, select "Cancel analysis". If saving has begun, wait for it to finish.

### Step 4. Find the household's answer

An Agent is one simulated household in this example. A cohort is a group of answers you can compare.

1. Check the run identifier at the top of "Reflection Dashboard".
2. Under "Agent type", choose `Resident` if there is more than one type.
3. Open "Cohorts". Start with "All agents" on the left.
4. In "Decisions in this cohort", choose the decision about leaving after the warning. "Response distribution" shows how often each choice occurred.
5. Select the choice for leaving to narrow the answers. If nobody chose it, check what households chose instead.

   ![On "Cohorts", the bushfire question has 200 answers from 100 households. The "Leave" filter selects 120 answers.](images/reflection/cohorts.png)

6. Under "Agent responses", select the identifier of the household without a car. If you need to look it up, use the profile workbook in Step 5.

   ![In "Agent responses", the arrow points to household 1, which chose "Leave".](images/reflection/agent-responses.png)

7. Read "Answer" and, when shown, "Story". Check the quotes in the opening, supporting and closing steps against the household's own words.

   ![The supporting step quotes the offer of a lift. The original "Answer" says the household can leave with its neighbour.](images/reflection/household-answer.png)

Look for a specific link between the offer and the choice. Did the household say it could leave because a neighbour offered a lift? Or did it mention only the warning?

If a graph appears, follow the sources and themes behind the selected choice. The graph summarises answers. Check the original words before drawing a conclusion.

If you see "Reveal response", select it to read an answer outside the current filter. To compare households, return to "All agents" and check the neighbour's answer and the household away from bushland. Clear any choice filter that hides them.

### Step 5. Save the evidence

Choose a private folder. The workbooks can contain household profiles and full answers.

1. Select "Export" in the sidebar. You should see "Export workbooks".
2. Select "Browse" to choose a folder. Its path appears in "Save location".

   ![Arrows mark "Browse" beside "Save location" and the "Export workbooks" button below it.](images/reflection/export-workbooks.png)

3. Select "Export workbooks". Wait for the page to show where it saved the files.
4. Open the new folder in File Explorer on Windows or Finder on a Mac. Its name starts with `charts_reflection_` or `reflection_dataset_`. Repeat exports get a number such as `_2` to preserve earlier copies.

| Workbook | What to look for |
|---|---|
| `profiles_pathways.xlsx` | On "Profiles", when available, find `no car relies on neighbour` and `near bushland`. Note the `agent_id` for one matching household. |
| `tasks.xlsx` | Find that household's task and recorded choice. |
| `labels.xlsx` | Check the themes assigned to its answers. |
| `interactions.xlsx` (optional) | Check which contacts the simulation recorded. |
| `chart_data.xlsx` | Read "Guide" and, if present, "Data issues" before using the figures. |

### Step 6. Check what the records support

In `interactions.xlsx`, check "Coverage" first. Look for `complete` for the records you need. Read "Issues" if anything is missing.

![On "Coverage", the rows for citations, inputs and relationships all show "complete" in this example.](images/reflection/coverage.png)

1. In "Relationships", look for contact from the neighbour to the household before the decision.
2. In "Inputs", check what information was available to the household.
3. In "Citations", check whether the household referred to that information in its reasoning.

   ![In this example, the "Relationships" row shows 1 under both "observed_in_inputs" and "observed_cited".](images/reflection/relationships.png)

Read the household’s answer to check whether it mentions a lift. A contact record alone cannot tell you what the neighbour offered.

| What you find | How to read it |
|---|---|
| A blank cell or `ERROR` | A value does not apply or is unavailable. Do not count it as zero. |
| "This sheet requires finalized cohorts." | The sheet needs additional group results. You can still read the saved answers. |
| A count of `0` with complete coverage | The simulation recorded no such events for that selection. |

## Come back later

On "Start Reflection", look under "Saved reflections". Select "Open dashboard" beside a saved result to inspect it without a model call.

![Under "Saved measurements", the arrow marks "Open dashboard" for the example file.](images/reflection/open-dashboard.png)

Resuming or retrying an online analysis may cost more. Under "Unfinished analyses", select "Continue reflection" to use the original settings. "Retry thematic analysis" can also make paid requests.

Deletion permanently removes the saved result or unfinished work. To remove a result or unfinished analysis, select "Delete" on its card. Check the filename before selecting "Confirm delete". Select "Cancel" to keep it.

## Use a local model

Start Ollama on your computer. Download your chosen chat model and `qwen3-embedding:8b`. The second model compares themes by meaning.

On each tab in Step 2, choose "Ollama". Leave "Ollama host" set to `http://localhost:11434`. Select "Test connection" and look for "Connected". Confirm the provider, choose the downloaded chat model and save the settings. Local Ollama uses no API key and has no provider fee. Return to Step 3.

![Arrows mark "Ollama" and "Test connection" below the local address.](images/reflection/ollama-settings.png)

## Import a large file

The import limit is 40 GiB. Allow three times the file size plus 64 MiB of free space. Keep the file unchanged while it copies.

1. Under "Input source", choose "Import local file".
2. Open "Import local file · up to 40 GiB".
3. Paste the full path into "JSON file path".

   ![The "Import local file" option opens a field for the "JSON file path".](images/reflection/import-file.png)

4. Select "Import local file". Check the filename, size and source run number, then continue at Step 2.

A file can fit the import limit but still be too large to analyse. Allow up to 32 MiB per record. Analysis can load 64 MiB per Agent type. Report views can load 128 MiB each.

## If something goes wrong

| What you see | What to do |
|---|---|
| "Upload not ready" | Choose the finished simulation's Reflection file. Keep keys, settings and databases out of the upload. |
| "Run selected analyses" is grey | Hover over it for the reason. Check that "Run thematic analysis" is ticked and both model settings are saved. |
| "Codebook unavailable" | Remove the optional file even if the page says both model settings are missing. |
| Theme grouping stops with Ollama | Download `qwen3-embedding:8b` and select "Continue reflection". |
| Theme grouping stops with direct OpenAI | Resuming keeps the same provider. A fresh run may repeat charges. Repeat Steps 1 to 3 with "OpenRouter" or "Ollama" for "Theme Grouping". |
| "Folder chooser unavailable" | Paste the folder path into "Save location". |
| "Export workbooks" is grey | Fix the file access issue shown and select "Retry". If offered, "Export original four workbooks" omits `interactions.xlsx`. |
| "Workbooks saved (display error)" | Check the destination folder before exporting again. |

## Close the software

Wait for all runs and exports to finish. Press Enter or Return in the start window to close all three apps.

See the [worked example](worked-example.md) to follow the household from its profile to its decision.
