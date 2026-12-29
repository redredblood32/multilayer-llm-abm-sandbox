# Profile Builder user guide

Profile Builder creates a population for your simulation. Each simulated person or household is called an Agent. You describe the group, and a language model writes a short profile for each Agent.

The [worked example](../../../docs/worked-example.md) asks how a household without a car managed to leave after a bushfire warning. Picture three fictional households. One has a car. Another lives near bushland and relies on a neighbour for transport. The third lives away from bushland.

You'll create 100 households. You choose how many should have cars and how many should live near bushland. You'll look for individual households in the results.

## Before you start

Install the software using the [setup instructions](../../../docs/installation.md). Steps 1 to 3 need no model or API key. To generate profiles, you need a language model, an AI tool that reads and writes text.

- For local use, start Ollama on your computer. Download the model you want to use in Ollama first. There is no provider fee for running it locally.
- For online use, get an API key from OpenAI or OpenRouter. Treat this key like a password. The service receives the text you submit and may charge for each request.

Setup is free. Online charges can start when you review the rules in Step 5. Generating the profiles usually makes many more requests.

## Create your first population

### Step 1. Open a project

1. Double-click `Windows/Start.cmd` on Windows or `macOS/Start.command` on a Mac. The home page opens in your browser. Keep the start window open.
2. Select "Pre-Simulation". You'll see "Profile Builder".
3. In the sidebar, select "New project".
4. In "Project name", enter `Bushfire Warning Study`.

   ![The project name is Bushfire Warning Study. An arrow points to "Create and open".](images/profile-create.png)

5. Select "Create and open". Check that the name follows "Active:" in the sidebar.

Keep this project open. Changing projects clears the form. A group you saved on the page could still be in the table.

### Step 2. Name the group

Under "Agent population configuration", enter `Resident` in "Agent type". Each household gets this label, whether it owns a car or needs a lift.

### Step 3. Describe the households

1. Under "Population sampling setup", leave "Population Size (N)" at `100`.

   ![Arrows mark Resident under "Agent type" and 100 under "Population Size (N)".](images/profile-group.png)

2. Replace the example age rows with the four rows below. Use the blank row at the bottom to add the fourth.

   | variable | value | proportion |
   |---|---|---|
   | vehicle access | has car | 0.65 |
   | vehicle access | no car relies on neighbour | 0.35 |
   | location | near bushland | 0.60 |
   | location | away from bushland | 0.40 |

   A variable is something that differs between households. Its proportion tells you how common each value should be. For example, `0.65` means you want 65 of the 100 households to have a car.

   Give each variable at least two values. The proportions for each variable must add up to `1`.

   ![The four household rows with arrows pointing to the vehicle access proportions of 0.65 and 0.35.](images/profile-targets.png)

3. Leave "Optimizer settings" as they are.
4. Select "Lock Optimizer Setup". Look for "Locked". If you see an error, check the spelling and totals in each group of rows.

### Step 4. Choose the models

Under "Large language model (LLM) settings", you'll see three jobs. Steps 4 to 8 use fictional replies and results.

| Tab | What the model does | Example reply in plain language |
|---|---|---|
| "Viability rule review" | Looks for combinations that would be impossible. | All four combinations of location and vehicle access are possible. |
| "Viability checks" | Checks proposed households against the rules. | Yes, a household near bushland can depend on a neighbour for transport. |
| "Profile generation" | Fills in the household's details. | This household lives near bushland. It has no car and relies on a neighbour. |

You can use the same model for all three. Repeat these steps on each tab.

1. Under "Provider", choose "Ollama", "OpenAI" or "OpenRouter".
2. For an online service, enter its API key if needed. Press Enter or Return. "Key stored" means the key is saved locally.
3. Select "Lock Provider". The model list appears.
4. Choose a "Model". For Ollama, check that you've downloaded the exact model you select. The picture shows one example.

   ![Arrows mark "Ollama" under "Provider" and "qwen3.8:27b" under "Model".](images/profile-model.png)

5. Select "Lock LLM Configuration". Check for "Locked" before moving to the next tab.

   ![An arrow points to "Lock LLM Configuration" below "Timeout (seconds)".](images/profile-lock.png)

### Step 5. Check the rules

Under "Viability rules and instructions", keep the supplied text.

1. Select "Lock rule-review instructions".
2. Select "Lock viability instructions".
3. Select "Lock generation instructions".

The next step sends your targets and instructions to the chosen model. An online service may charge each time you repeat it.

4. Select "Review viability rules". Wait until you can select "Confirm viability rules".

   In this example, the table says "empty". The model found no combinations to rule out.

   ![The empty table sits between "Review viability rules" and "Confirm viability rules". Arrows mark both buttons.](images/profile-rules.png)

5. Read each rule. For example, a household can live away from bushland and still need a lift. A rule excluding that combination would change your population.
6. If the rules suit your study, select "Confirm viability rules". Do this even if the list is empty. Look for "Locked".

"Marginal conflict" means the rules exclude a value you asked for. Review the targets or instructions before proceeding.

### Step 6. Save the group

Keep this tab open until generation starts. Refreshing or closing it can erase the groups you queue here.

1. Under "Saved population configurations", select "Save new configuration".
2. Check that row "O1" lists `Resident`, a population of `100` and the status "Ready". The form clears so you can add another group.

   ![Arrows mark "Save new configuration" and "Ready" in the row for 100 Resident households.](images/profile-save.png)

### Step 7. Generate the profiles

Check the project name in the sidebar. Look for "Ready" beside "Generate agent profiles". Larger groups take longer and can cost more.

Online services can charge for checks and writing across the entire population.

1. Select "Generate all profiles". Progress appears on the page.

   ![The section says "Ready". An arrow points to "Generate all profiles".](images/profile-generate.png)

2. Watch for "Action required". This means the tool reached its limit while trying to match your targets. "Accept" allows more attempts and may cost more. "Reject" continues with the candidates already available.
3. Wait for "Population build complete".

   ![An arrow marks "Population build complete". The example shows 100 Agents saved to the project.](images/profile-complete.png)

To stop early, select "Cancel generation". The other builders won't receive a partial population.

### Step 8. Check the result

1. Under "Results and export", look for "Published". The other builders can now use the population in your local project.

   ![Arrows mark "Published" and the example count of 100 out of 100 profiles.](images/profile-published.png)

2. Under "Stage 1 target fit", compare "Target" with "Stage 1 achieved" in the `has car` row. Here, both show `65.00%`. Your figures may differ.

   If you also see "Stage 2 achieved", use that column for the final population.

   ![Arrows mark the 65.00% result for households with a car and the "Download result" button.](images/profile-results.png)

3. Select "Download result" to keep a copy. The summary is in `profile_builder_report.docx` inside the ZIP archive.
4. Open `profiles.csv` in the archive. Look for a household near bushland without a car.

   Here are the first four columns for three example households.

   | profile_index | agent_type | vehicle access | location |
   |---|---|---|---|
   | 0 | Resident | has car | near bushland |
   | 1 | Resident | no car relies on neighbour | near bushland |
   | 2 | Resident | has car | away from bushland |

   In this example, household `1` needs a lift. Note the `profile_index` for the household you find in your file.

Under "Handoffs", check that "Profile data for Pathway Builder" says "Available". The number beside it identifies the saved version.

## What to do next

Keep the same project selected. No file upload is needed.

- Choose [Pathway Builder](pathway_builder.md) to explore what households might consider doing after a warning.
- Choose [Network Builder](network_builder.md) to connect households using just their profiles.

If you publish a new population, repeat Pathway Builder to include pathways for those households.

## Change your settings

- To use a spreadsheet, select "Upload target proportions" before locking. Use a `.csv` or `.xlsx` file with the three column names from Step 3.
- Reviewing rules again can incur another charge. To change a saved group, select "Edit" on its row. Use "Unlock Optimizer Setup" to change proportions. Lock the setup and review the rules again. Select "Update selected configuration" when finished.
- To change a model, select "Unlock LLM Configuration" on its tab. To change services too, select "Unlock Provider". Lock your choices again.

## If something goes wrong

| What you see | What to do |
|---|---|
| A button is grey | Check each earlier section for "Locked". Check all three model tabs. |
| "Population build stopped" | Read the error. Check that Ollama is running and has the model, or check your online key and connection. For a timeout, unlock the model and increase "Timeout (seconds)". |
| "Population built but could not be saved" | Free some disk space. Generating again can incur fresh charges. |
| "Download result" is missing | Wait for the run to finish. After a failed or cancelled run, "Handoffs" may still show an earlier population. |

To return later, open `Windows/Start.cmd` or `macOS/Start.command`. Select "Pre-Simulation". Choose your study under "Project". Look under "Results and export" for the download.
