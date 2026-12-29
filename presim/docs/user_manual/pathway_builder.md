# Pathway Builder user guide

Pathway Builder creates possible responses for Agents to consider. Each possible response is called a pathway.

In the fictional [bushfire example](../../../docs/worked-example.md), a household without a car might ask a neighbour for a lift. That possibility belongs in its pathways. Use the simulation record to check whether anyone offered or took a lift.

This step is optional. To use household profiles alone, go straight to [Network Builder](network_builder.md).

## Before you start

Use a population published in [Profile Builder](profile_builder.md). Each group needs at least two variables. The example `Resident` households have `vehicle access` and `location`. Names and identification numbers don't count.

A language model is an AI tool that reads and writes text. Start Ollama with your models downloaded, or have an OpenAI or OpenRouter API key ready. Treat your API key like a password.

You can create pathways on your computer with Ollama and local text comparison. Running a simulation with those pathways later requires an OpenRouter key and may cost money. If you want to keep the simulation local too, skip pathways and use profiles alone.

## Create your first pathways

### Step 1. Check the project

1. Open "Pre-Simulation" from the home page. Keep the start window open.
2. Under "Project", choose `Bushfire Warning Study`. Check the name next to "Active:".
3. Under "Handoffs", check that "Profile data for Pathway Builder" says "Available".

   ![The arrow marks "Available" for Pathway Builder. Network Builder has profiles only.](images/pathway-handoffs.png)

4. Select "Pathway Builder". The model settings appear at the top.

### Step 2. Choose two models

Open "Large language model (LLM) settings". The sample replies and results below are fictional.

| Tab | What the model does | Example reply in plain language |
|---|---|---|
| "Pathway generation" | Writes a possible response for a household. | I could ask a neighbour for a lift. |
| "Pathway similarity review" | Checks whether two responses mean the same thing. | “Ask a neighbour for a lift” and “Ask a neighbour for a ride” mean the same thing. |

Repeat these steps on both tabs. You may use the same model twice. Leave the other three tabs alone for now.

![Arrows point to the "Pathway generation" and "Pathway similarity review" tabs.](images/pathway-models.png)

1. Choose a "Provider".
2. If you use an online service, enter its API key if needed. Press Enter or Return. Look for "Ready". For Ollama, select "Test Connection" and check for "Connected".
3. Select "Lock Provider". The model list appears.
4. Choose a "Model". For Ollama, use a model already on your computer. The picture shows one example.

   ![The arrows mark "Ollama" under "Provider" and "qwen3.8:27b" under "Model".](images/pathway-model.png)

5. Select "Lock LLM Configuration". Check that both tabs offer "Unlock LLM Configuration" when finished.

   ![An arrow points to "Lock LLM Configuration" below the model settings.](images/pathway-lock.png)

### Step 3. Check the households

1. Look under "Profile population" for "Loaded". If needed, select "Import from Bushfire Warning Study".
2. Check "Imported population". Look for `Resident`, `100` Agents and `2` variables. "Order" fills in later.
3. Under "Agent type for this pathway configuration", choose `Resident`.

   ![The imported population has 100 Agents and two variables. Arrows mark the count and the Resident selection.](images/pathway-population.png)

Leave "Variable groups" as shown. "Maximum pathway depth" tells you how many variables the tool can consider together. Here the depth is `2`, so it can consider transport and location together.

### Step 4. Choose where to compare text

The tool compares responses using embeddings. These are lists of numbers that help it recognise similar meanings.

1. Under "Pathway generation and similarity review", open "Advanced similarity review settings".
2. Find "Embedding settings". Check "Embedding backend" even if you chose Ollama above.

The default is "OpenRouter". It can send text online and incur charges during the run.

3. To compare text on your computer, choose "Local". Look for the caption mentioning `Qwen3-Embedding-4B`. Keep an internet connection for the first run. The tool downloads this model separately from Ollama.

   ![An arrow points to "Local" under "Embedding backend". The caption names Qwen3-Embedding-4B.](images/pathway-local.png)

If you prefer "OpenRouter", check for "Ready". If needed, enter your key in "OpenRouter API key for embeddings" and press Enter or Return.

### Step 5. Save the group

Keep this tab open until the run starts. Refreshing, switching projects or replacing the population can clear the rows you save here.

1. In the right column, find "Focus lens". Replace the text with `What might a household consider after a bushfire warning? Include transport, help from neighbours and when to leave.`
2. Check "Runtime prompt preview" to see what the model will read.

   ![Arrows mark the bushfire question in "Focus lens" and the "Runtime prompt preview" below it.](images/pathway-focus.png)

3. Under "Pathway configuration", select "Save new configuration". Look for "O1" under "Saved pathway configurations".

   ![Arrows mark "Save new configuration" and row "O1" for 100 Resident households.](images/pathway-save.png)

If there are several Agent types, select each in turn in Step 3. Save one row per type.

### Step 6. Generate the pathways

Look for "Ready to run". If you see "Run blocked", check the two model tabs, the embedding settings and the saved rows.

The next button starts model requests for all saved groups. Online models and OpenRouter embeddings may each cost money.

1. Select "Run All Pathway Orders".

   ![Arrows point to "Ready to run" and "Run All Pathway Orders".](images/pathway-ready.png)

2. Watch "Live Pathway run" for progress and questions. A request for confirmation waits for your answer.
3. Wait for "Memory-pathway run complete".

   ![The arrow marks "Memory-pathway run complete". The message confirms that the tool saved the pathways.](images/pathway-complete.png)

Two questions may interrupt a run.

| What you see | What to do |
|---|---|
| "Confirm large LLM review workload" | Check the number of extra requests. These can cost money. Select "Confirm classifier workload" to allow them or "Cancel Batch" to stop. |
| "Activate publication" | This replaces the pathways used by the project. Select it to use this result. Select "Cancel Batch" to keep the earlier one. |

### Step 7. Read a household's pathways

1. Scroll to "Profile survey". You can read the results without running a survey.
2. Under "Completed run", choose the run you just finished.
3. In "Graph view", select "Full pathways".
4. Use "Agent profile" to find a household near bushland without a car. In this example, it's "Resident · Agent 1".

   ![Arrows mark "Full pathways" under "Graph view" and "Resident · Agent 1" under "Agent profile".](images/pathway-graph.png)

5. Move the pointer over an orange diamond to read a pathway. Does the household consider asking for help?

   ![The diamond connects vehicle access and location. The example reads “I could ask a neighbour for a lift.”](images/pathway-household.png)

To keep a copy, select "Prepare report" under "Completed run". You can prepare and download it without calling a language model.

![An arrow points to "Prepare report".](images/pathway-report.png)

When the report is ready, select "Download results and report ZIP".

![The download button replaces "Prepare report" when the ZIP archive is ready.](images/pathway-download.png)

## What to do next

Under "Handoffs", look for "Agent data for Network Builder: Available · with pathways".

![The Network Builder line under "Handoffs" says "Available · with pathways".](images/pathway-network.png)

Open [Network Builder](network_builder.md) in the same project and use the project data. Keep the ZIP for your records.

Publishing new profiles makes the earlier pathways out of date. Run Pathway Builder again to use pathways with the new households.

## Stop and return later

- Select "Pause" to save your place. Wait for "Paused" before closing the software. If you see "Pause delivery unconfirmed", select "Retry Pause".
- Resuming online requests can cost money. Reopen the same project and select "Resume" below "Saved pathway configurations".
- Cancelling ends this run permanently. Use "Cancel Batch" only if you are prepared to start again. An earlier published result stays in place.

## Ask an optional survey question

A survey lets you ask households directly what they would consider. Its answers are separate from the simulation.

1. Lock the "Question planning", "Evidence search" and "Chat" tabs as in Step 2.
2. Under "Profile survey", choose the "Completed run".
3. Set "Number of agents" to `3` for this example. The tool picks three households at random. More respondents mean more model calls.

   Leave "Respondent type" at "Pathway agents". The paired option asks each household twice, with and without pathways.

4. In "Survey questions or instructions", enter these two lines. The second line allows a free-text answer.

   ```text
   Q1: Who could you ask for a lift?
   type: free
   ```

Online charges can start with planning. Running the survey can add charges for each respondent.

5. Select "Prepare survey".

   ![Arrows mark three Agents, the question about a lift and "Prepare survey".](images/pathway-question.png)

6. Under "Review the survey plan", check the question. Look for "Open" under "Type" for a free-text answer.

   ![The example plan lists Q1 as "Open". An arrow points to "Run survey".](images/pathway-plan.png)

7. Select "Run survey" if the question is right.
8. Read the "answer" column. In this example, Agent 1 replies “I could ask my neighbour.” Your survey may pick different households.

   ![Three example replies appear under "answer". Arrows mark Agent 1’s reply and "Download Excel".](images/pathway-answers.png)

9. Select "Download Excel" to save the answers.

## If something goes wrong

| What you see | What to do |
|---|---|
| "Unavailable" under "Profile population" | Lock "Pathway generation". Check that the active project has a published population. |
| "Inspection only" | Clear the spreadsheet upload. Select "Import from Bushfire Warning Study". |
| "Missing" | Check that each group has two or more variables. Add any missing variable in Profile Builder and generate the profiles again. |
| "Memory-pathway run stopped" | Check your model, connection and key. "Continue Pathway run" uses the saved settings. Some requests can repeat and cost money. |
| "Pathway results built but could not be saved" | Free disk space. Select "Continue Pathway run" to retry saving. |
| "Checkpoint unavailable" | You can't resume from this point. Starting a new run can repeat charges. |
