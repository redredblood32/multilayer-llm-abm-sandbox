# Pathway Builder user guide

Pathway Builder uses an agent’s profile to suggest how its characteristics might influence a decision. Each suggestion is a **pathway**. In the fictional [bushfire example](../../../docs/worked-example.md), a household near bushland without a car might consider asking a neighbour for a lift. Check the simulation record to see whether anyone asked for, offered or accepted a lift.

**Pathway Builder is optional.** To use profiles alone, go straight to [Network Builder](network_builder.md).

[Create pathways](#create-your-first-pathways) · [Pause or resume](#pause-or-resume-a-run) · [Inspect and download results](#inspect-and-download-results) · [Optional survey](#ask-an-optional-survey-question) · [Troubleshooting](#troubleshooting)

## Before you start

- Publish a population in [Profile Builder](profile_builder.md). Each agent type needs at least two profile variables. The example uses `vehicle access` and `location` for the `Resident` households. The agent type and system identifiers do not count.
- Choose a language model, an AI tool that reads and writes text. For local generation, start Ollama with the models you have downloaded. Models marked `:cloud` or `-cloud` run online. For OpenAI or OpenRouter, have your API key ready and keep it private.

**Check where your text goes.** You can create pathways locally by using downloaded Ollama models for both tasks and selecting **Local** for text comparison in Step 4. During simulation, the Simulation Engine sends text to OpenRouter to search pathways. This requires an OpenRouter key and may incur charges. To keep the simulation local, use profiles alone and downloaded local models throughout.

## Create your first pathways

### Step 1. Check the project

1. Open **Pre-Simulation** from the home page. Keep the start window open.
2. Under **Project**, select `Bushfire Warning Study`. Check the name beside **Active**.
3. Under **Handoffs**, check that **Profile data for Pathway Builder** shows **Available** followed by the profile revision.

   ![The project has profiles available for Pathway Builder. Network Builder currently has profiles only.](images/pathway-handoffs.png)

4. Select **Pathway Builder**.

### Step 2. Configure the two model tasks

Under **Large language model (LLM) settings**, configure the first two tabs. The same model can perform both tasks. The other three tabs are for the [optional survey](#ask-an-optional-survey-question).

| Tab | Purpose | Fictional example |
|---|---|---|
| **Pathway generation** | Suggests a response based on the household’s characteristics. | “I could ask a neighbour for a lift.” |
| **Pathway similarity review** | Checks pairs of pathways when the similarity score leaves their meaning uncertain. | “Ask for a lift” and “ask for a ride” express the same idea. |

![The first two tabs are Pathway generation and Pathway similarity review.](images/pathway-models.png)

On **each** tab, follow these steps.

1. Choose a **Provider**.
2. For OpenAI or OpenRouter, enter your key if needed, press Enter or Return and look for **Ready**. For Ollama, select **Test Connection** and look for **Connected**.
3. Select **Lock Provider** to display the model list.
4. Choose a **Model**. For local use, select a model you have downloaded in Ollama.

   ![An example configuration with Ollama as the provider and qwen3.8:27b as the model.](images/pathway-model.png)

5. Select **Lock LLM Configuration**. When both tasks are ready, each tab offers **Unlock LLM Configuration**.

   ![Lock LLM Configuration appears beneath the model settings.](images/pathway-lock.png)

### Step 3. Check the population and select an agent type

1. Under **Profile population**, look for **Loaded**. If needed, select **Import from Bushfire Warning Study**.
2. In **Imported population**, check the `Resident` row. The example has `100` agents and `2` variables. **Order** shows **Not configured** until you save a configuration.
3. Under **Agent type for this pathway configuration**, choose `Resident`.

   ![The imported population contains 100 agents and two variables. Resident is selected.](images/pathway-population.png)

Leave **Variable groups** at the defaults. **Maximum pathway depth** limits how many variables the model can consider together. At depth `2`, it can consider vehicle access and location together.

### Step 4. Choose where to compare text

Pathway Builder compares meanings using embeddings, which represent text as lists of numbers. **Embedding backend** defaults to **OpenRouter**, even if you chose Ollama in Step 2.

Under **Pathway generation and similarity review**, open **Advanced similarity review settings**. Find **Embedding settings** and choose an **Embedding backend**.

| Choice | What to check |
|---|---|
| **Local** | Look for `Qwen3-Embedding-4B` in the caption. Keep an internet connection for the first run so the tool can download this model separately from Ollama. |
| **OpenRouter** | This sends text online and may incur charges. If needed, enter the **OpenRouter API key for embeddings**, press Enter or Return and check for **Ready**. |

![The Local embedding backend uses Qwen3-Embedding-4B.](images/pathway-local.png)

### Step 5. Save one configuration per agent type

Keep this browser tab open until the run starts. Refreshing, switching projects or replacing the population can clear saved configurations.

1. In the right column, replace the text in **Focus lens** with the following prompt.

   ```text
   What might a household consider after a bushfire warning? Include transport, help from neighbours and when to leave.
   ```

2. Check **Runtime prompt preview** to see how your instructions appear with a sample pair of variables. The preview may use placeholder values.

   ![The Focus lens contains the bushfire question. Runtime prompt preview appears below it.](images/pathway-focus.png)

3. Under **Pathway configuration**, select **Save new configuration**. In **Saved pathway configurations**, look for the first row, `O1`, covering the 100 households.

   ![Save new configuration adds row O1 for the Resident households.](images/pathway-save.png)

4. If the population has several agent types, select each remaining type in turn as in Step 3. Check its settings and focus, then save one configuration for that type.

### Step 6. Generate the pathways

Look for **Ready to run**. If you see **Run blocked**, follow the instructions beside it. Check the population, both model tabs, the embedding settings and the saved configurations.

![Ready to run and the Run All Pathway Orders button.](images/pathway-ready.png)

**Run All Pathway Orders** starts requests for every saved configuration. Online models and OpenRouter embeddings can each incur charges.

Select **Run All Pathway Orders** and watch **Live Pathway run**. If the run asks for confirmation, it will wait for your answer.

| Prompt | Decision |
|---|---|
| **Confirm large LLM review workload** | Check the number of extra requests and consider the cost. Select **Confirm classifier workload** to proceed or **Cancel Batch** to stop. |
| **Activate publication** | Select **Activate publication** to replace the project’s current pathways with this result. Select **Cancel Batch** to keep the earlier result. |

**Cancel Batch** ends this run permanently. To continue later, [pause the run](#pause-or-resume-a-run).

When **Memory-pathway run complete** appears, the project has saved the pathways. You can now [inspect and download the results](#inspect-and-download-results).

![Memory-pathway run complete confirms that the pathways were saved.](images/pathway-complete.png)

## Pause or resume a run

- Select **Pause** and wait for **Paused** before closing the software. If **Pause delivery unconfirmed** appears, select **Retry Pause**.
- Reopen the same project and select **Resume** below **Saved pathway configurations**. The run continues from the last saved checkpoint. Some requests may repeat and incur charges.

## Inspect and download results

You can inspect pathways and prepare a report without running a survey or making further model requests.

1. Scroll to **Profile survey** and select the **Completed run** you want to inspect.
2. Under **Graph view**, choose **Full pathways**.
3. Under **Agent profile**, find a household near bushland without a car. The screenshot shows **Resident · Agent 1**. Your household may have a different number.

   ![Full pathways is selected for Resident · Agent 1.](images/pathway-graph.png)

4. Move the pointer over an orange diamond to read a pathway. Check whether the household considers asking for help.

   ![An orange diamond connects vehicle access and location to the suggestion “I could ask a neighbour for a lift.”](images/pathway-household.png)

5. To keep a copy, select **Prepare report** under **Completed run**.

   ![Prepare report appears below the completed run.](images/pathway-report.png)

6. When the report is ready, select **Download results and report ZIP**.

   ![The ZIP download replaces Prepare report.](images/pathway-download.png)

## What to do next

Under **Handoffs**, check that **Agent data for Network Builder** shows **Available · with pathways**.

![Network Builder can use the profiles with their pathways.](images/pathway-network.png)

Open [Network Builder](network_builder.md) in the same project and use the project data. Keep the ZIP for your records. If you publish new profiles, run Pathway Builder again to generate pathways for the new population.

## Ask an optional survey question

A survey records how selected households answer a question outside the simulation. The answers are separate from the decisions recorded during a simulation.

1. Configure and lock **Question planning**, **Evidence search** and **Chat** as in Step 2. Check the embedding backend from Step 4.
2. Under **Profile survey**, select the **Completed run**.
3. Set **Number of agents** to `3` to draw three households at random. Leave **Respondent type** at **Pathway agents**. The paired option asks each selected household twice, once with pathways and once with its profile alone. More respondents mean more model requests.
4. Enter these two lines in **Survey questions or instructions**. The second line allows a free-text answer.

   ```text
   Q1: Who could you ask for a lift?
   type: free
   ```

5. Online charges can begin during planning. Select **Prepare survey** when you are ready.

   ![The survey asks three households who they could ask for a lift. Prepare survey starts planning.](images/pathway-question.png)

6. Under **Review the survey plan**, check the question and confirm that **Type** shows **Open**. If you need to revise the question, select **Discard prepared survey** and prepare a new plan.

   ![The plan lists Q1 as Open and offers Run survey.](images/pathway-plan.png)

7. Select **Run survey** to send the approved question. Online services may charge for each respondent.
8. Read the **answer** column. In the example, Agent 1 replies “I could ask my neighbour.” Your sample and answers may differ.

   ![Three sample answers appear above Download Excel.](images/pathway-answers.png)

9. Select **Download Excel** to save the answers.

## Troubleshooting

| Where you see the message | What to do |
|---|---|
| **Unavailable** under **Profile population** | Lock the **Pathway generation** model. Check that the active project has a published population. |
| **Inspection only** | Clear the CSV or Excel upload. Select **Import from Bushfire Warning Study** to use the project’s published profiles. |
| **Missing** beside a model task | Lock the model on the indicated tab. |
| **Missing** under **Profile population** | Check that each agent type has at least two profile variables. If necessary, add a variable in Profile Builder, generate and publish the profiles again, then reimport them. |
| **Missing** under **Saved pathway configurations** | Save one configuration for each agent type. |
| **Memory-pathway run stopped** | Read the error. Check the model, connection and key. **Continue Pathway run** uses saved settings. Some requests may repeat and incur charges. |
| **Pathway results built but could not be saved** | Check project storage and free disk space if needed. Select **Continue Pathway run** to retry saving. |
| **Checkpoint unavailable** | You cannot resume from this checkpoint. Starting again may repeat charges. |
