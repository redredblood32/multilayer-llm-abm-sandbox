# Reflection Engine user guide

Use Reflection Engine to compare the reasons agents give for their decisions. You can read the answers behind each theme and export the records to Excel.

In the [bushfire tutorial](worked-example.md), follow a household near bushland that has no car. Did a neighbour offer a lift before the decision? Did the household mention that offer when explaining its choice? These questions need different records.

[Analyse a run](#analyse-your-first-run) · [Read an answer](#step-4-read-a-household-response) · [Export](#step-5-export-the-workbooks) · [Check the evidence](#step-6-check-the-evidence-for-the-decision) · [Saved work](#return-to-saved-work) · [Troubleshooting](#troubleshooting)

## Before you start

- **New analysis.** Save the Reflection file from a finished [Simulation Engine run](../sim/docs/user_manual/simulation_engine.md). The filename looks like `reflection_signals_simulation_engine_<run_id>.json`. JSON is the format the two tools use to exchange results.
- **Saved analysis.** [Open the dashboard](#return-to-saved-work) to read the results without uploading the file or calling a model again.
- **Model choice.** Thematic analysis uses a large language model (LLM) to group similar reasons. This guide uses OpenRouter. Have your private API key ready, or follow the [local Ollama instructions](#use-a-local-model).

Opening a file, saving settings and reading saved results are free. An online provider receives the text sent for analysis and may charge for requests.

## Analyse your first run

### Step 1. Open the simulation file

1. If the software is closed, double-click `Windows/Start.cmd` on Windows or `macOS/Start.command` on a Mac. Keep the start window open.
2. On the home page, select **Reflection**. The **Start Reflection** page opens.
3. Under **1. Upload simulation results**, leave **Input source** on **Upload JSON** for files up to 200 MB. For larger files, [import the file from disk](#import-a-large-file) and return to item 6.

   ![Upload JSON and the Upload button under Simulation results file.](images/reflection/upload-results.png)

4. Under **Simulation results file**, choose the Reflection JSON file.
5. Under **Agent types found**, check the number of completed responses. Check the counts marked **need review** and **failed** separately. Tasks that needed no response are expected and do not count as failures.
6. Under **2. Analyses**, keep **Run thematic analysis** selected. Leave **Generate decision rules** off for this exercise.

### Step 2. Save settings for both model tasks

Under **3. Reflection LLM settings**, save a model on each tab. You can use the same model twice.

| Tab | Purpose | Provider for this task |
|---|---|---|
| **Response Analysis** | Identify reasons and supporting passages in each answer. | OpenRouter, Ollama or direct OpenAI |
| **Theme Grouping** | Compare reasons and group similar ones. | OpenRouter or Ollama. Direct OpenAI cannot finish the comparison. |

Refreshing the page before launch can clear the selected file and model settings. Your saved API key remains on this computer.

If you use [Ollama](#use-a-local-model), follow the local instructions on both tabs. For OpenRouter, start on **Response Analysis**.

1. Under **Provider**, select **OpenRouter**.
2. Paste your key into **OpenRouter API key**. Look for **API key saved**. Skip this step if you see **Saved key in use**.
3. Select **Confirm provider**. The **Model** menu appears.

   ![OpenRouter and Confirm provider on the Response Analysis tab.](images/reflection/confirm-provider.png)

4. Select a model your account can use. Keep the other settings as they are.
5. Select **Save model settings** and check for **Model settings saved**.

   ![The Model menu and Save model settings button.](images/reflection/save-model.png)

6. Open **Theme Grouping** and repeat items 1 to 5.

   ![Theme Grouping has its own Confirm provider button.](images/reflection/theme-grouping.png)

Leave **Labelling codebook (optional)** empty for this exercise.

### Step 3. Start the analysis

**Online charges can begin here.** Both reading the responses and comparing themes can incur charges. Closing the browser tab leaves the analysis running.

1. Select **Run selected analyses**. Look for **Analysis running**. If the file and settings match an unfinished analysis, Reflection can resume it.

   ![Run selected analyses appears below the saved model settings and empty codebook field.](images/reflection/run-analyses.png)

2. Wait for **Reflection Dashboard** to open. If you leave the page, [reopen the saved result](#return-to-saved-work).

To stop, select **Cancel analysis**. Once the software starts saving the results, wait for it to finish.

### Step 4. Read a household response

An agent represents one household in this exercise. A cohort is a group of answers you can compare. One household can answer at several decision points, so an answer count can exceed the household count.

1. On **Reflection Dashboard**, check the run identifier. Under **Agent type**, select `Resident` if several types appear.
2. Open **Cohorts** and start with **All agents** on the left.
3. Under **Decisions in this cohort**, select the question about leaving after the warning. **Response distribution** shows how often each choice occurred.
4. Select `Leave` to filter the responses. If nobody chose it, inspect the choices that were recorded.

   ![In this example, 100 households gave 200 answers. The Leave filter selects 120 answers.](images/reflection/cohorts.png)

5. Under **Agent responses**, select a household without a car. If you need its ID, [export the profile workbook](#step-5-export-the-workbooks) and return here.

   ![Household 1 chose Leave in this example.](images/reflection/agent-responses.png)

6. Read **Answer** and, if shown, **Story**. Compare the opening, supporting and closing quotes with the original answer. Record the household ID, decision point and exact words.

   ![A supporting step quotes an offer of a lift. The household’s answer says it can leave with its neighbour.](images/reflection/household-answer.png)

Did the household describe an offer, say it hoped to get a lift or mention only the warning? A graph can help locate related sources and themes. Read the answer itself before attributing a reason.

To compare the driver and a household away from bushland, return to **All agents** and clear any choice filter hiding them. If **Reveal response** appears, use it to read an answer outside the current filter.

### Step 5. Export the workbooks

Choose a private folder. The files can include full profiles and answers.

1. In the sidebar, select **Export**. Look for **Export workbooks**.
2. Select **Browse**, choose a folder and check **Save location**.

   ![Browse, Save location and Export workbooks.](images/reflection/export-workbooks.png)

3. Select **Export workbooks**. Wait for the page to show the saved location.
4. Open the new folder in File Explorer or Finder. Its name begins with `charts_reflection_` or `reflection_dataset_`. Repeat exports add a suffix such as `_2` to preserve earlier copies.

| Workbook | What to check |
|---|---|
| `profiles_pathways.xlsx` | On **Profiles**, if available, find `no car relies on neighbour` and `near bushland`. Note the household’s `agent_id`. |
| `tasks.xlsx` | Match the run, household, decision point and task to the recorded choice. |
| `labels.xlsx` | Check the themes assigned to the answer. |
| `interactions.xlsx` (when available) | Check who contacted whom and what the recipient could see and cited. |
| `chart_data.xlsx` | Read **Guide** and, if present, **Data issues** before using the figures. |

### Step 6. Check the evidence for the decision

In `interactions.xlsx`, start with **Coverage**. Look for `complete` for the records you need. Read **Issues** if anything is missing. If you lack the workbook or the relevant coverage, you may be able to report the household’s explanation without being able to verify an offer.

![Coverage shows complete for citations, inputs and relationships in this example.](images/reflection/coverage.png)

Keep the same simulation run throughout. Use **Actors** to match the household and driver to their actor keys.

1. **Relationships** — Look for the driver as sender and the household as recipient. Check the decision point and tick. A rejected delivery does not show that the message arrived.
2. **Inputs** — Check whether the message appeared in the household’s inputs for the decision you are studying.
3. **Citations** — Check whether the household cited that input for the relevant task. Match the input key and decision context.

   ![The Relationships row shows 1 for both observed_in_inputs and observed_cited.](images/reflection/relationships.png)

In the screenshot, one delivery appeared in an input and one was cited. Those counts alone cannot tell you what the neighbour offered or which words the household used. Compare them with the answer in Step 4.

| What you find | How to read it |
|---|---|
| A blank cell or `ERROR` | The value does not apply or is unavailable. Do not treat it as zero. |
| “This sheet requires finalized cohorts.” | The sheet needs additional group results. You can still read saved answers. |
| A count of `0` with complete coverage | The simulation recorded no such events for that selection. |

## Return to saved work

On **Start Reflection**, find **Saved reflections**. Check the filename before choosing an action.

- **Read a result.** Under **Saved measurements** or **Completed reflections**, select **Open dashboard**. Continue at Step 4 without a model call.

  ![Open dashboard beside an entry under Saved measurements.](images/reflection/open-dashboard.png)

- **Continue work.** Under **Unfinished analyses**, read the message before selecting **Continue reflection**. Some recoveries can rebuild themes using OpenAI via OpenRouter. Continuing or selecting **Retry thematic analysis** when offered may repeat paid requests.
- **Delete work.** Select **Delete** on the relevant card. Check the filename again. **Confirm delete** permanently removes the saved result or unfinished work. Choose **Cancel** to keep it.

## Use a local model

Start Ollama and download a chat model and `qwen3-embedding:8b`. The second model compares themes by meaning. For local processing, avoid model names ending in `:cloud` or `-cloud`.

On **Response Analysis** and **Theme Grouping**, repeat these steps.

1. Set **Provider** to **Ollama** and leave **Ollama host** at `http://localhost:11434`.
2. Select **Test connection** and check for **Connected**.

   ![The local Ollama address and Test connection button.](images/reflection/ollama-settings.png)

3. Select **Confirm provider**, choose the downloaded chat model and select **Save model settings**.

Once both tabs are saved, continue at Step 3. Local Ollama requires no API key and has no provider fee.

## Import a large file

Import files up to 40 GiB from disk. Allow three times the file size plus 64 MiB of free space. Keep the source unchanged while it copies.

The import limit is separate from the processing limits. Each record must fit within 32 MiB. Analysis allows 64 MiB per agent type and report views allow 128 MiB per agent type.

1. Under **Input source**, select **Import local file**.
2. Open **Import local file · up to 40 GiB**.
3. Paste the full path in **JSON file path**.

   ![Import local file exposes the JSON file path field.](images/reflection/import-file.png)

4. Select **Import local file**. Check the filename, size and source run number. Under **2. Analyses**, select **Run thematic analysis** and continue at Step 2.

## Troubleshooting

| What you see | What to do |
|---|---|
| **Upload not ready** | Choose the Reflection file from a finished simulation. Keep credentials, settings and databases out of the upload. |
| **Run selected analyses** is grey | Hover over it for the reason. Check **Run thematic analysis** and save both model tabs. |
| **Codebook unavailable** | Remove the optional file even if both model settings appear to be missing. |
| Theme grouping stops with Ollama | Download `qwen3-embedding:8b` and select **Continue reflection** if available. |
| Theme grouping stops with direct OpenAI | Check the recovery message. If a fresh analysis is needed, repeat Steps 1 to 3 with OpenRouter or Ollama for **Theme Grouping**. A fresh analysis may repeat charges. |
| **Folder chooser unavailable** | Paste the folder path into **Save location**. |
| **Export workbooks** is grey | Resolve the file access issue and select **Retry**. If offered, **Export original four workbooks** omits `interactions.xlsx`. |
| **Workbooks saved (display error)** | Check the destination folder before exporting again. |

## Close the software

Wait for all runs and exports to finish. Press Enter or Return in the start window to close all three apps.

Return to the [worked example](worked-example.md) to follow the household from its profile to its decision.
