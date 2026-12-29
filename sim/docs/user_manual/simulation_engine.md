# Simulation Engine user guide

Simulation Engine turns a published network into a simulation. You choose what agents know, when they can act and which decisions they can make. The engine records their responses and interactions for analysis in Reflection.

This guide follows the fictional [worked example](../../../docs/worked-example.md). You’ll give 100 households a bushfire warning, let neighbours exchange messages and save the records you need to check whether a household without a car received an offer of a lift.

[Set up the simulation](#run-your-first-simulation) · [Start the run](#step-8-start-and-monitor-the-run) · [Save for Reflection](#step-9-save-the-result-for-reflection) · [Save a design](#save-your-work-and-return-later) · [Change a design](#change-a-design) · [Troubleshooting](#troubleshooting)

## Before you start

- **Network.** Publish a network of connected `Resident` households in [Network Builder](../../../presim/docs/user_manual/network_builder.md). Note the project name and revision. Each household is an agent. To send a message, it needs a connection in the direction of the recipient.
- **Storage.** Keep the start window open. Allow at least 256 MB of free space for recovery files on a local drive. Choose a folder outside the software folder, cloud storage and mounted drives.
- **Language model.** A large language model (LLM) writes each household’s responses. For local use, download a model in Ollama. Models ending in `:cloud` or `-cloud` run online. OpenAI and OpenRouter each require a private API key.
- **Pathways.** If your network includes behavioural pathways, you also need an OpenRouter key. The engine sends text to OpenRouter to find relevant pathways, even when a local model writes the responses.

Setting up the simulation is free. Once you select **Run Simulation**, online providers receive the text you send and may charge for requests. Even a short run with 100 households can involve many requests. To keep this example local, use a network built from profiles alone and downloaded local models for all six roles.

## Run your first simulation

### Step 1. Import your network

The simulation project holds your design and a copy of the network. A new publication in Network Builder replaces the network available to import. It does not update a copy you’ve already imported.

> **Save existing work first.** Switching projects discards unsaved edits. A successful import replaces the open design without asking. Select **Update checkpoint** before either action if you need to keep your edits.

1. On the home page, select **Simulation**. Open **Project & artefacts**.
2. Select **+ New project**. Enter `Bushfire Warning Study` in **Project name** and select **Create project**.
3. Check the name under **Active project**.
4. Under **Published Project Network**, choose the publication from Pre-Simulation. Match its name and revision to Network Builder. If it’s missing, select **Refresh Networks**.

   ![The published network for Bushfire Warning Study and the Import Network button.](images/import-network.png)

5. Select **Import Network**. Look for **Project network loaded**. The window closes and the network appears in **Layer view**.

### Step 2. Give the households a question

A cluster lets you apply the same settings to several agents. Each household keeps its own profile, memory and connections.

#### Enable messages and check the role

1. Under **Elements**, expand the layer containing the households. Select the cluster row to open the **Design window**. Selecting the chart only highlights a row.

   ![The Imported Cluster · Resident row under Elements.](images/select-cluster.png)

2. Open **Cluster runtime**. Check **Allow sharing** and select **Save shared runtime settings**. This applies the settings to the whole cluster.

   ![Allow sharing and Save shared runtime settings.](images/cluster-runtime.png)

3. Open **Shared identity**. Check that **Shared agent role** reads `Resident`. If the role is correct, keep the imported identity. If you change it, select **Save shared identity**. This applies the same role and public description to every member.

> Leave **Import child profiles (CSV)** untouched. Uploading a file immediately replaces every household’s profile, including unsaved edits, and assigns the new rows at random.

#### Write the question and its two possible answers

1. Open **Tasks and behaviour**. In **Task context**, enter `Your household has received a bushfire warning. Yellow means a warning in your area. Red means the fire is closer.` This gives the colours on the map their meaning.
2. If the list is empty, select **Add task or question**. In **Task or question text**, enter `Will your household leave or stay after the bushfire warning?`
3. Under **Response format**, choose **Fixed choices**. The first allowed response appears.

   ![The bushfire question, Fixed choices and Add allowed response.](images/fixed-choices.png)

4. Enter `LEAVE` in **Saved value** and `Leave` in **Display label**. The engine records the saved value.
5. Select **Add allowed response**. Under **Edit allowed response**, choose **Allowed response 2**. Enter `STAY` in **Saved value** and `Stay` in **Display label**.
6. In **Behaviour instructions**, enter `Use your vehicle access, location and messages. You may ask a neighbour for a lift or offer one. Explain what influenced your decision.`
7. Select **Save tasks and behaviour draft**. Check that the saved draft count updates.

#### Set the rule for answering

1. Open **Task selection rules** and enter `Answer the warning question on each turn. Reconsider your choice if you receive a message.`
2. Select **Save task-selection draft**. With the example settings, you should see **2 of 2 required drafts saved**.

You can leave **Decomposition subagent** and **Tool Planner** unchanged for this example. If you add instructions for breaking down tasks, select **Save decomposition draft**. If you change tool settings, select **Save Tool Planner draft**. Additional settings can increase the required draft count. Check the count before publishing.

#### Publish the design and lock the network

Publishing applies saved drafts to every household in the cluster and can overwrite individual designs. Closing the window alone leaves the drafts unapplied.

1. Select **Publish design to child agents**.

   ![Both required drafts are saved and the design is ready to publish.](images/publish-design.png)

2. Select **Close** to return to **Layer view**. Repeat the design steps for any other clusters in the network.
3. Select **Lock** below **System Architecture**. Look for **Network Design locked**.
4. Select **Update checkpoint** to keep a copy before setting up the map.

The network lock checks roles and profile variables. The engine checks the questions and instructions later, before the run.

### Step 3. Set up the map

1. Open **ABM view** and select **Parameters**.
2. Under **Select grid and subgrid size**, choose **12 x 3**. The map has 12 cells on each side. Each tile spans 3 cells on each side, giving you 16 tiles.
3. Choose **Manual design** under **Authoring mode** and **Bushfires** under **Simulation type**.

   ![A 12 x 3 grid with Manual design and Bushfires selected.](images/parameters.png)

4. Select **Lock grid size**. You can now place the households.

### Step 4. Place households and mark two fire stages

#### Place the households

1. In **ABM view**, open **Spawn & Colour**. On the left, choose **Uniform Random** under **Pattern**.
2. Select **Save Layer Spawn** for each layer. Check that every layer is saved.

   ![The Resident layer contains 100 households. Uniform Random is selected.](images/spawn-design.png)

3. Select **Lock Spawn Design**. The **Color Design** controls open on the right.

Random placement ignores the `location` in a household’s profile. A household described as `near bushland` can land on any tile. To locate a household, open **Parameters** and choose it under **Element** in **Grid inspector**.

#### Set the decision points

A decision point is a stage when eligible households can act. In this example, one tile changes from yellow to red. The other tiles stay white.

1. In **Spawn & Colour**, choose **Decision point 1**. Select one tile on the map.
2. Under **Color**, choose **yellow** and select **Apply Color**. Check that the tile turns yellow.

   ![The yellow tile at Decision point 1 and the Save DP grid button.](images/paint-tile.png)

3. Select **Save DP grid**. Wait for **Saved** before selecting **Add new decision point**. The new grid inherits the previous colours.
4. At **Decision point 2**, select the yellow tile. Choose **red** under **Color** and select **Apply Color**.
5. Select **Save DP grid**. Check that the tile is red and the grid shows **Saved**.

   ![Tile 5 is red and the second decision point is saved.](images/second-stage.png)

6. Select **Lock ABM Design**. The remaining setup tabs become available.

### Step 5. Set turn budgets and profile visibility

#### Give neighbours on white tiles a turn

The **budget** sets how many turns a household can take while the same colour rule applies. A budget of `0` leaves it inactive. Give households on unpainted white tiles a chance to respond, even if the fire is elsewhere.

1. Open **Lifecycle & Exposure**. In **Lifecycle Configuration**, find the `Resident` row for **white**.
2. Double-click `0` in the **budget** column. Type `1` and press Enter or Return. Leave yellow and red at `1`.

   ![The Resident budget is 1 for white tiles.](images/white-budget.png)

3. Select **Lock Lifecycle Configuration**.

**What happens at the second decision point?** A household on the tile that changes from yellow to red gets a fresh turn. A household that stays on white carries over its remaining budget. If it used its only turn, it cannot answer a later request for a lift while that rule still applies.

#### Choose what neighbours can see

1. In **Exposure Design**, choose `Resident` under **Owner Agent type**.
2. For the connected `Resident` audience, select `vehicle access` if you want neighbours to see who has a car. Leave the selection empty to share only the public description.

   ![The connected Resident audience can see vehicle access.](images/exposure-design.png)

3. Select **Lock Exposure Design**. Check that both sections are locked.

Only fields present in every profile of that type appear here. If no connected audience appears, check that the imported network has links between households.

### Step 6. Set the execution order

A budget determines whether a household can act. The execution order determines when it gets a turn.

1. In **ABM view**, open **Execution**. Under **Regular Execution**, choose the imported cluster in **Tag to append**.
2. Select **Add**. Look under **Execution Order:** for the cluster. This schedules its active members together.
3. Add any other clusters you want to act. Check that each appears once.

   ![The Resident cluster appears once in the execution order.](images/execution-order.png)

4. Select **Lock the Simulation Loop**. Check for **Locked**.

### Step 7. Choose the language models

Open **LLM Models**. Under **Role group**, select **Agent**. You can use one model for all six roles. Repeat the following steps for **Task Planner**, **Decomposition**, **Responder / Narrator**, **Summary**, **Tool Planner** and **Tool Execution**.

1. Select the role under **Model roles**. Choose a service under **Available Providers**.
2. For OpenAI or OpenRouter, enter the provider’s API key if prompted. Press Enter or Return to save it locally. For Ollama, select **Test Connection**. Success confirms Ollama is running.
3. Under **Model**, choose the model. For local use, select a downloaded model without the `:cloud` or `-cloud` suffix. If **Verify selected model** appears, select it to check availability.

   ![Task Planner with Ollama and a selected model.](images/model-roles.png)

4. Check **Role overview** for **Ready** before moving to the next role.

   ![Task Planner marked Ready in Role overview.](images/model-ready.png)

#### If the network includes pathways

Both options under **Embedding model** send text to OpenRouter to match tasks with pathways. The default choice can lock without a key and then fail during the run.

1. Select **Pathway embeddings**.
2. If **OpenRouter API key** appears, enter your key and press Enter or Return. The field disappears when the app recognises the saved key.

   ![Pathway embeddings with the OpenRouter API key field.](images/pathway-embeddings.png)

#### Lock the model settings

Select **Lock Agent LLM Configuration**. Look for **Locked** on the role cards. When all earlier sections are locked, **Run** becomes available.

![Six roles ready to lock.](images/model-lock.png)

### Step 8. Start and monitor the run

1. Open **Run**. If you see **Needs attention**, select **Review all setup issues** and resolve them before continuing.
2. Check **Run storage**. Keep the default local folder if it has enough free space.
3. Review **Enable watcher**. The watcher can restart an interrupted run automatically. It respects **Pause Simulation** and **Cancel Simulation**.

   ![Enable watcher and Run Simulation.](images/start-simulation.png)

   > **Check costs before starting.** Online requests can incur charges, including requests during automatic recovery. Closing the browser tab leaves the simulation running. Keep the start window open.

4. Select **Run Simulation**. The engine saves the settings and shows **Live progress**.
5. Follow the households in **Live input** and **Live responses**. Check **Failures** if progress stops.

   ![In this example, Resident 1 receives an offer of a lift and chooses to leave.](images/live-responses.png)

6. Wait for **Simulation complete**. The download controls appear under **Run controls**.

To take a break, select **Pause Simulation** and wait for **Simulation paused**. To stop the run, select **Cancel Simulation**. These controls are unavailable during final verification and publication of the results. See [Recover a run](#recover-a-run) before restarting.

![Pause Simulation and Cancel Simulation under Run controls.](images/pause-simulation.png)

### Step 9. Save the result for Reflection

1. Under **Run controls**, select **Download Reflection data**. For files over 8 MB or of unknown size, use **Save Reflection data to Downloads** instead.

   ![Download Reflection data below Download report.](images/reflection-data.png)

2. Find `reflection_signals_simulation_engine_<run_id>.json` in your downloads. The run identifier distinguishes this file from other runs. **Download report** saves a separate summary.
3. On the home page, select **Reflection**. Follow the [Reflection Engine guide](../../../docs/reflection.md) to open the JSON file and trace a household’s decision.

## Save your work and return later

| What you want to keep | How to save it |
|---|---|
| Unfinished edits and applied settings | Select **Update checkpoint** and wait for confirmation. You still need to save or publish the drafts before running. |
| A named copy of the applied design | In **Project & artefacts**, enter an **Artifact name** and select **Save**. The automatic copy made when you start a run also contains only applied settings. |

![Bushfire Warning Study entered as the artifact name beside Save.](images/save-design.png)

**Save current edits first.** Loading a copy immediately replaces the open design.

1. Open **Project & artefacts**. Choose your project under **Active project**.
2. Choose the copy under **Saved artifacts**.

   ![The saved design for Bushfire Warning Study and Load artifact.](images/load-design.png)

3. Select **Load artifact**. Look for **Simulation artifact loaded**.

Saved copies exclude API keys. If you see **Provider credentials required**, enter the missing keys in **LLM Models**.

## Change a design

Wait until there is no active run. Select **Update checkpoint** before unlocking the design. Unlock only the sections needed for your change.

- **Model.** Select **Unlock Agent LLM Configuration**, change the role and lock the group again.
- **Turn budget.** Select **Unlock Lifecycle Configuration**, adjust the budget and lock it again.

For changes to the map or network, follow the sequence below and stop when you reach the part you want to edit.

1. **Colours.** Unlock the model settings, lifecycle and exposure. Select **Unlock Simulation Loop**, then **Unlock ABM Design**. Switching **Authoring mode** erases the colours you painted.
2. **Placement.** Select **Unlock Spawn Design**. This clears colours and later settings.
3. **Network.** Select **Unlock grid size and reset ABM design**. This clears the map and later settings. In **Layer view**, select **Unlock**.

To edit one household, open its row under **Elements**. Use **Save identity**, **Save agent runtime settings** and **Save agent design** for their respective sections. Publishing the cluster again can overwrite individual changes. Lock the edited sections again before running.

## Troubleshooting

| What you see | What to do |
|---|---|
| The network will not load | Check that no run is active and the network is unlocked. Select **Refresh Networks** and check the revision. If necessary, publish again in Network Builder. |
| **Network Design could not be locked** | Check that each household has an **Agent role** and at least one saved profile variable. |
| **Lock ABM Design** is unavailable | Check each decision point for **Unsaved changes**. Select **Save DP grid** on each unfinished grid. |
| **Run** reports missing instructions | [Unlock the network](#change-a-design), return to the cluster, save the drafts and select **Publish design to child agents**. Rebuild any cleared settings and lock the design again. |
| **Checkpoint not saved** | Read the message. If a write failed, check free space and write access. Use **Retry checkpoint** to retry the same snapshot. For invalid settings, correct them and create a new checkpoint. |
| The run page closed | Reopen **Simulation**. Check **Active project** in **Project & artefacts**, then open **Run**. |
| **Simulation status unavailable** | Select **Retry simulation status** in **Project & artefacts**. The run may still be active. |

### Recover a run

Continuing a run or retrying a model request may incur further charges. **Restart Simulation** and **Retry Simulation** begin a new attempt from the start. The new attempt loses partial progress and can repeat paid work.

| Situation | Action |
|---|---|
| Paused or interrupted | Select **Continue Simulation** when available to resume from saved progress. |
| **Waiting for provider** | Check your provider account or restart local Ollama. Select **Retry unresolved operation**. |
| Finished but awaiting verification | Select **Retry finalization** to check saved results without making new model calls. |
| Reflection data missing | Look for **Download diagnostic capture** or **Save diagnostic capture to Downloads**. Reflection can use `reflection_signals_capture.json` only if the embedded data passes validation. |

![Continue Simulation for a paused run.](images/continue-simulation.png)
