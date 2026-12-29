# Profile Builder user guide

Profile Builder creates a synthetic population for your simulation. You set the proportions of characteristics in the population. The software proposes combinations of those characteristics, and a language model checks them and writes a profile for each agent.

In the [worked example](../../../docs/worked-example.md), each agent represents one of 100 fictional households. You’ll set targets for vehicle access and location, then use the finished profiles to find a household near bushland that relies on a neighbour for transport.

[Set up the population](#set-up-the-population) · [Generate profiles](#generate-profiles) · [Check the results](#check-the-results) · [Troubleshooting](#troubleshooting)

## Before you start

Follow the [setup instructions](../../../docs/installation.md). **You can complete Steps 1–3 without a model or API key.** Stop when the population settings show **Locked**.

To continue, choose how to run the language model.

- **Local model.** Start Ollama and download the model you intend to use. Running a downloaded model on your computer carries no provider fee. Models marked `:cloud` or `-cloud` run online.
- **Online provider.** Have an OpenAI or OpenRouter API key ready. Treat it like a password. The provider receives the text you submit and may charge per request. Charges can begin at **Review viability rules** in Step 5. Generating profiles usually makes many more requests.

## Set up the population

### Step 1. Open a project

1. Double-click `Windows/Start.cmd` on Windows or `macOS/Start.command` on a Mac. Keep the start window open.
2. On the browser home page, select **Pre-Simulation**. Profile Builder opens.
3. In the sidebar, select **New project**. Enter `Bushfire Warning Study` in **Project name**.

   ![The project name and the Create and open button.](images/profile-create.png)

4. Select **Create and open**. Check the project name beside **Active** in the sidebar.

Keep this project selected. Switching projects clears the form, but groups you queued earlier may still appear in the table.

### Step 2. Name the group

Under **Agent population configuration**, enter `Resident` in **Agent type**. Every household in this group shares the same label.

### Step 3. Set the target proportions

1. Under **Population sampling setup**, leave **Population Size (N)** at `100`.

   ![The Resident group has a target population of 100.](images/profile-group.png)

2. Replace the sample age rows with the four rows below. Use the blank row at the bottom to add the fourth.

   | variable | value | proportion |
   |---|---|---|
   | vehicle access | has car | 0.65 |
   | vehicle access | no car relies on neighbour | 0.35 |
   | location | near bushland | 0.60 |
   | location | away from bushland | 0.40 |

   Each variable needs at least two distinct values. Its proportions must add up to `1`. The targets describe each variable separately. For example, `0.65` means you want 65 households with a car. You also want 60 near bushland. You haven’t specified how many households meet both conditions.

   ![The two vehicle access proportions are 0.65 and 0.35.](images/profile-targets.png)

   To use a spreadsheet instead, select **Upload target proportions** before locking the setup. Use a `.csv` or `.xlsx` file with the same three column names.

3. Keep the default **Optimizer settings**. Select **Lock Optimizer Setup**. If you see an error, check the spelling and totals for each variable.

**Stop here for the exercise without a model.** Once **Population sampling setup** shows **Locked**, you’ve finished defining the population targets.

## Generate profiles

### Step 4. Choose a model for each task

Open **Large language model (LLM) settings**. You can use the same model on all three tabs. The replies and results below illustrate the fictional example. Your results may differ.

| Tab | What the model does | Example in plain language |
|---|---|---|
| **Viability rule review** | Identifies impossible combinations. | All four combinations of vehicle access and location are possible. |
| **Viability checks** | Checks each proposed household against the rules. | A household near bushland can depend on a neighbour for transport. |
| **Profile generation** | Writes the household’s profile. | This household lives near bushland. It has no car and relies on a neighbour. |

Repeat these steps on **each of the three tabs**.

1. Under **Provider**, choose **Ollama**, **OpenAI** or **OpenRouter**.
2. For an online service, enter its API key if needed. Press Enter or Return. **Key stored** means the key is saved locally.
3. Select **Lock Provider** to see the model list.
4. Choose a **Model**. For local use with Ollama, select the exact model you downloaded.

   ![Ollama is selected with qwen3.8:27b as the example model.](images/profile-model.png)

5. Select **Lock LLM Configuration**. Check for **Locked** before moving to the next tab.

   ![Lock LLM Configuration appears below Timeout (seconds).](images/profile-lock.png)

### Step 5. Review and confirm the rules

Under **Viability rules and instructions**, keep the supplied text. Select **Lock rule-review instructions**, **Lock viability instructions** and **Lock generation instructions**.

**The next action sends your targets and instructions to the selected model.** An online provider may charge for each review.

1. Select **Review viability rules**. Wait until **Confirm viability rules** becomes available.

   ![The completed review shows an empty table between the review and confirmation buttons.](images/profile-rules.png)

2. Read each proposed rule and its reason. In this example the table says **empty** because the model proposed no exclusions. A rule excluding households away from bushland that need a lift would change the population.
3. If you see **Marginal conflict**, the rules exclude every combination containing a value with a positive target. You can still confirm, but the population cannot meet that target under those rules. Check your targets and instructions before continuing.
4. If the rules suit your study, select **Confirm viability rules**, even for an empty list. Look for **Locked**.

### Step 6. Queue the group

**Keep this browser tab open until generation starts.** Refreshing or closing it can clear the queue.

1. Under **Saved population configurations**, select **Save new configuration**.
2. Check that the first row, `O1`, shows `Resident`, a population of `100` and **Ready**. The form resets so you can add another group with a different agent type.

   ![The saved Resident configuration shows 100 agents and Ready.](images/profile-save.png)

### Step 7. Generate the profiles

Check the active project and every row in **Saved population configurations**. For this example, only the `Resident` group should appear. Look for **Ready** beside **Generate agent profiles**.

**Generation processes every queued group.** Online providers can charge for both the checks and the writing. Larger populations can take longer and cost more.

1. Select **Generate all profiles** and follow the progress on the page.

   ![The Generate agent profiles section is ready to run.](images/profile-generate.png)

2. If **Action required** appears, population matching has reached its current limit. **Accept** allows more attempts and may increase costs. **Reject** ends the search and continues with the candidates already available.
3. Wait for **Population build complete**.

   ![The completion message confirms that 100 agents were saved to the project.](images/profile-complete.png)

To stop early, select **Cancel generation**. The other builders won’t receive a partial population.

## Check the results

### Step 8. Verify the population and download a copy

1. Under **Results and export**, check the **Profiles** count and look for **Published**. This means the population is available to the other builders in the active local project.

   ![The published example shows 100 of 100 profiles.](images/profile-published.png)

2. In **Stage 1 target fit**, compare **Target** with **Stage 1 achieved** for each value. In the example, both figures for `has car` are `65.00%`.

   If the builder selected profiles from a larger pool, look in **Stage 1 versus MMR fit**. Use **Stage 2 achieved** for the final population.

   ![The Stage 1 table shows 65.00% for households with a car. Download result appears below the table.](images/profile-results.png)

3. Select **Download result** and extract the ZIP archive. Open `profile_builder_report.docx` for the summary and `profiles.csv` for the final profiles. Any `stage1_profiles` files describe the earlier candidate pool.
4. In `profiles.csv`, find a household near bushland without a car. These are the first four columns for three example households.

   | profile_index | agent_type | vehicle access | location |
   |---|---|---|---|
   | 0 | Resident | has car | near bushland |
   | 1 | Resident | no car relies on neighbour | near bushland |
   | 2 | Resident | has car | away from bushland |

   In this example, household `1` needs a lift. Record the `profile_index` from your own file. If you’re following the worked example, also record the identifiers of a second household with a car and a third away from bushland.

## What to do next

Keep the same project selected. The other builders read the saved profiles directly, so you can continue without uploading the ZIP.

- **Add optional pathways.** Under **Handoffs**, check that **Profile data for Pathway Builder** shows **Available**. The number after `r` identifies the saved revision. Open [Pathway Builder](pathway_builder.md) to explore what households might consider doing after a warning. If you publish a new population, generate its pathways again.
- **Connect households using profiles alone.** Check that **Agent data for Network Builder** shows **Available · profile only**. Open [Network Builder](network_builder.md).

## Return to a project

Start the software again with `Windows/Start.cmd` or `macOS/Start.command`. Select **Pre-Simulation** and choose the study under **Project**. Look in **Results and export** for the completed download.

## Change your settings

- **Change target proportions.** Select **Edit** beside the saved group, then **Unlock Optimizer Setup**. Change the proportions and lock the setup again. Repeat Step 5, including all three instruction locks. The provider may charge for another review. Select **Update selected configuration** to save the changes.
- **Change a model.** Select **Unlock LLM Configuration** on the relevant tab. To change services, also select **Unlock Provider**. Lock the provider and model again as needed.

## Troubleshooting

| What you see | What to do |
|---|---|
| A button is grey | Check the locks in the preceding sections. To generate profiles, you need at least one saved group and all three model tabs locked. |
| **Population build stopped** | Read the error. Check that Ollama is running with the selected model available, or check your online key and connection. For a timeout, unlock the model, increase **Timeout (seconds)** and lock it again. |
| **Population built but could not be saved** | Check the active project and available disk space. Free space if needed. Generating again may incur further charges. |
| **Download result** is missing | Wait for the build to finish. After a failed or cancelled build, **Handoffs** may still refer to an earlier population. |
