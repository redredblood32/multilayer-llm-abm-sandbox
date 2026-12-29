# Simulation Engine user guide

Use Simulation Engine to set the situation, choose when Agents take turns and record their decisions.

In the fictional [worked example](../../../docs/worked-example.md), you’ll give 100 households a bushfire warning and let neighbours exchange messages. You can then check whether anyone offered a lift to a household without a car.

## Before you start

Use [Network Builder](../../../presim/docs/user_manual/network_builder.md) to publish a network of connected `Resident` households. Each household is an Agent. An Agent needs a connection in the right direction to send a message to a neighbour.

Keep the start window open. Allow at least 256 MB of free space on a local disk for the run. Use a folder outside the software folder, away from cloud storage and mounted drives.

You need a language model, the AI that writes each household's responses. You can use a downloaded model running locally in Ollama without a provider fee. OpenAI and OpenRouter require an API key, a password for the service.

If you included pathways, you also need an OpenRouter key. Pathways describe actions a household might consider. Searching them during a run uses an online service even if the household's model runs locally.

Setup in Simulation Engine is free. Online services receive text from your simulation and can charge you from "Run Simulation" onwards. With 100 households, even a short run can involve many requests.

## Run your first simulation

### Step 1. Import your network

Switch projects only after saving your work. Switching discards unsaved edits.

1. On the home page, select "Simulation". Simulation Engine opens.
2. Select "Project & artefacts". You can see your simulation projects and the networks available to import.
3. Select "+ New project".
4. In "Project name", enter `Bushfire Warning Study`.
5. Select "Create project". Check the name under "Active project".
6. In "Published Project Network", choose the matching publication from "Pre-Simulation". If it is missing, select "Refresh Networks".

   ![Arrows mark the published network for Bushfire Warning Study and the "Import Network" button.](images/import-network.png)

Importing replaces the open design immediately, without asking. For a design you want to keep, select "Update checkpoint" before importing.

7. Select "Import Network". Look for "Project network loaded". The window closes and the network appears in "Layer view".

The simulation project holds your design. Importing gives it a copy of the published network. If you publish another version, choose that version when you next import.

### Step 2. Give the households a question

A cluster is a group of Agents you can set up together. Each household keeps its own profile, memory and connections. For this example, work on the whole imported cluster.

1. In "Elements", expand the layer containing the households.
2. Select the cluster row. The "Design window" opens. Clicking the chart only highlights a row.

   ![Under "Elements", an arrow points to the "Imported Cluster · Resident" row.](images/select-cluster.png)

3. Open "Cluster runtime". Check that "Allow sharing" is selected so households can exchange messages.
4. Select "Save shared runtime settings". The settings apply to every household in this cluster.

   ![Arrows mark "Allow sharing" and "Save shared runtime settings".](images/cluster-runtime.png)

5. Open "Shared identity". Check that "Shared agent role" reads `Resident`.

Saving the shared identity applies the same role and public description to every member. Keep the imported identity if it is correct.

6. If you changed the role, select "Save shared identity".
7. Open "Tasks and behaviour".

Leave "Import child profiles (CSV)" alone. It replaces every household's profile immediately and assigns the new rows at random.

Use these example entries to make the warning part of the task. Choosing a fire colour later does not write a warning for you.

1. In "Task context", enter `Your household has received a bushfire warning. Yellow means a warning in your area. Red means the fire is closer.`
2. Select "Add task or question" if the list is empty. A question form appears.
3. In "Task or question text", enter `Will your household leave or stay after the bushfire warning?`
4. Choose "Fixed choices" under "Response format". The first allowed response appears.

   ![The bushfire question with arrows pointing to "Fixed choices" and "Add allowed response".](images/fixed-choices.png)

5. In "Saved value", enter `LEAVE`. This is the value recorded for the choice.
6. In "Display label", enter `Leave`.
7. Select "Add allowed response".
8. Under "Edit allowed response", choose "Allowed response 2".
9. In "Saved value", enter `STAY`.
10. In "Display label", enter `Stay`.
11. In "Behaviour instructions", enter `Use your vehicle access, location and messages. You may ask a neighbour for a lift or offer one. Explain what influenced your decision.`
12. Select "Save tasks and behaviour draft". The saved draft count updates.

Now give the households a rule for when to answer.

1. Open "Task selection rules".
2. Enter `Answer the warning question on each turn. Reconsider your choice if you receive a message.`
3. Select "Save task-selection draft".
4. Open "Decomposition subagent". This section lets you add instructions for breaking down a task.
5. Leave the extra instructions empty and select "Save decomposition draft".
6. Open "Tool Planner". Leave its optional settings alone.
7. Select "Save Tool Planner draft". Check the count of required drafts.

Publishing applies your saved drafts to every member of the cluster. It can replace individual designs. Closing the window alone does not apply your work.

8. Select "Publish design to child agents".

   ![The count shows both required drafts are saved. The arrow points to "Publish design to child agents".](images/publish-design.png)

9. Select "Close". You return to "Layer view".
10. Repeat the design steps for any other clusters in the network.
11. Select "Lock" below "System Architecture". Look for "Network Design locked".

The lock checks roles and profile variables. The app checks the household questions and instructions later, before the run. Select "Update checkpoint" to keep a copy before setting up the map.

### Step 3. Set up the map

The map is a square grid. Each tile can hold households and change colour over time.

1. Open "ABM view".
2. Open "Parameters".
3. Under "Select grid and subgrid size", choose "12 x 3". This divides a grid 12 cells wide into 16 tiles.
4. Under "Authoring mode", choose "Manual design". You will paint the fire stages yourself.
5. Set "Simulation type" to "Bushfires".

   ![The grid size is "12 x 3", the mode is "Manual design" and the simulation type is "Bushfires".](images/parameters.png)

6. Select "Lock grid size". You can now place households.

### Step 4. Place households and mark two fire stages

1. Open "Spawn & Colour". The placement controls are on the left.
2. Under "Pattern", choose "Uniform Random". This scatters households across the map.
3. Select "Save Layer Spawn" for each layer. Check that every layer is saved.

   ![The Resident layer has 100 households. Arrows mark "Uniform Random" and "Lock Spawn Design".](images/spawn-design.png)

4. Select "Lock Spawn Design". The "Color Design" controls open on the right.

Random placement ignores the `location` in a profile. A household described as `near bushland` can land on any tile. To find a particular household, return to "Parameters" and choose it under "Element" in "Grid inspector".

Each decision point is a stage when households can take a turn. Start with a warning in one area.

1. In "Spawn & Colour", choose "Decision point 1".
2. Select a tile on the map.
3. Under "Color", choose "yellow".
4. Select "Apply Color". The selected tile turns yellow.

   ![One yellow tile at "Decision point 1". Arrows point to "yellow" under "Color" and to "Save DP grid".](images/paint-tile.png)

5. Select "Save DP grid". Look for "Saved".
6. Select "Add new decision point". The new stage starts with the same colours.
7. On "Decision point 2", select the yellow tile.
8. Choose "red" under "Color".
9. Select "Apply Color". The tile turns red.
10. Select "Save DP grid". Check that "Decision point 2" shows "Saved".

    ![Tile 5 is red at "Decision point 2". The grid shows "Saved" above "Save DP grid".](images/second-stage.png)

11. Select "Lock ABM Design". The remaining setup tabs become available.

### Step 5. Let neighbours respond

1. Open "Lifecycle & Exposure".
2. Find the `Resident` row for "white" in "Lifecycle Configuration".
3. Double-click the `0` in the "budget" column.
4. Type `1` and press Enter or Return. Leave the coloured rows at `1`.

   ![In "Lifecycle Configuration", the "budget" for Resident households on white tiles is 1.](images/white-budget.png)

5. Select "Lock Lifecycle Configuration".

A budget of zero keeps households on that colour inactive. White is the colour of unpainted tiles. A neighbour on a white tile needs a positive budget to answer a request for a lift.

Next, decide which details connected households can see about each other.

1. In "Exposure Design", choose `Resident` under "Owner Agent type".
2. For the connected `Resident` audience, select `vehicle access` if you want neighbours to see who has a car.

   ![The connected Resident audience can see "vehicle access". The arrow marks "Lock Exposure Design".](images/exposure-design.png)

3. Select "Lock Exposure Design". Both sections should be locked.

Only fields present in every profile of that type appear here. Leave the selection empty to show only the public description. If there is no connected audience, check that you imported a network with links between households.

### Step 6. Choose who takes a turn

1. Open "Execution".
2. Under "Regular Execution", choose the imported cluster in "Tag to append".
3. Select "Add". The cluster appears in "Execution Order:". This gives all active members a place in the order.
4. Add any other clusters you want to take turns. Check that each appears once.

   ![The Resident cluster appears once in "Execution Order". The second arrow marks "Lock the Simulation Loop".](images/execution-order.png)

5. Select "Lock the Simulation Loop". The status changes to "Locked".

### Step 7. Choose the language models

Open "LLM Models". LLM means large language model. Under "Model roles", you will see six jobs for the Agents. You can use one model for all six.

Ollama models ending in `:cloud` or `-cloud` run online. For local use, choose a model you have already downloaded.

For each job in the "Agent" group, follow these steps.

1. Select the job in "Model roles". Its settings appear in the middle.
2. Choose a service under "Available Providers".
3. For OpenAI or OpenRouter, enter the provider's API key if needed. Press Enter or Return to save it locally.
4. For Ollama, select "Test Connection". A successful connection only tells you that Ollama is running.
5. Choose a model under "Model". If "Verify selected model" appears, use it to check availability.

   ![Arrows mark "Task Planner", the "Ollama" provider and the model chosen for this job.](images/model-roles.png)

6. Check "Role overview". Look for "Ready" before moving to the next job.

   ![In "Role overview", the Task Planner card shows "Ready".](images/model-ready.png)

If you used Pathway Builder, do this before locking. Both choices under "Embedding model" send text to OpenRouter to match tasks with pathways. The default choice can lock without a key and fail during the run.

1. Select "Pathway embeddings".
2. If "OpenRouter API key" appears, enter the key and press Enter or Return. The field disappears once the saved key is recognised.

   ![Arrows mark "Pathway embeddings" and the empty "OpenRouter API key" field.](images/pathway-embeddings.png)

Select "Lock Agent LLM Configuration". Look for "Locked" on the role cards. With all earlier sections locked, "Run" opens for use.

![All six roles show as ready above "Lock Agent LLM Configuration".](images/model-lock.png)

### Step 8. Start the run

1. Open "Run". If you see "Needs attention", select "Review all setup issues" before continuing.
2. Check "Run storage". Keep the default local folder if it has enough space.
3. Review "Enable watcher". It can restart an interrupted run automatically. It respects "Pause Simulation" and "Cancel Simulation".

   ![Arrows mark "Enable watcher" and "Run Simulation".](images/start-simulation.png)

Online requests can cost money from the next step. Automatic recovery can make further requests. Closing the browser tab does not stop the run.

4. Select "Run Simulation". The app saves the settings and shows "Live progress".
5. Watch "Live input" and "Live responses" to follow the households. Check "Failures" if progress stops.

   ![In this example, Resident 1 receives an offer of a lift in "Live input" and chooses to leave in "Live responses".](images/live-responses.png)

6. Wait for "Simulation complete". The download controls appear under "Run controls".

To take a break, select "Pause Simulation" and wait for "Simulation paused". To stop the run, select "Cancel Simulation". Keep the start window open while work is in progress.

![Arrows mark "Pause Simulation" and "Cancel Simulation" under "Run controls".](images/pause-simulation.png)

### Step 9. Save the result for Reflection

1. Select "Download Reflection data". For files over 8 MB or of unknown size, select "Save Reflection data to Downloads" instead.

   ![Under "Run controls", the arrow points to "Download Reflection data" below "Download report".](images/reflection-data.png)

2. Find `reflection_signals_simulation_engine_<run_id>.json` in your downloads. The run identifier in the name distinguishes it from other runs.
3. On the home page, select "Reflection".
4. Follow the [Reflection Engine guide](../../../docs/reflection.md) to open the file and trace the household's decision.

"Download report" saves a separate summary of the run. Keep the Reflection data file for the next guide.

## Save your work and return later

While designing, select "Update checkpoint" to save unfinished edits as well as settings you have applied. Wait for confirmation. A checkpoint preserves drafts, but you still need to save or publish them before running.

"Save" in "Project & artefacts" and the automatic copy made at launch include only settings you have applied.

![Enter Bushfire Warning Study in "Artifact name" and select "Save".](images/save-design.png)

Loading a saved copy immediately replaces your open design. Save any changes you want to keep first.

1. Open "Project & artefacts".
2. Choose your project under "Active project".
3. Choose the copy under "Saved artifacts".

   ![Arrows mark "Saved artifacts" and "Load artifact" for Bushfire Warning Study.](images/load-design.png)

4. Select "Load artifact". Look for "Simulation artifact loaded".

Saved copies exclude API keys. If you see "Provider credentials required", enter the missing keys in "LLM Models".

## Change a design

Wait until there is no active run. Take a checkpoint first.

- To change a model, select "Unlock Agent LLM Configuration". Change the role and lock the group again.
- To change which households act, select "Unlock Lifecycle Configuration". Adjust the budget and lock it again.
- To edit colours, unlock the model settings, lifecycle, exposure and simulation loop first. Then select "Unlock ABM Design". Switching "Authoring mode" erases the colours you painted.
- To change placement, select "Unlock Spawn Design" after unlocking the map. This clears colours and later settings.
- To change the network, unlock placement first. "Unlock grid size and reset ABM design" clears the map and later settings. Then select "Unlock" in "Layer view".

For an individual household, open its row in "Elements". Use "Save identity", "Save agent runtime settings" and "Save agent design" for their respective sections. Publishing the cluster again can overwrite individual changes.

## If something goes wrong

| What you see | What to do |
|---|---|
| The network will not load | Select "Refresh Networks" and choose the publication again. If that fails, publish again in Network Builder. |
| "Network Design could not be locked" | Check each household has an "Agent role" and at least one saved profile variable. |
| "Lock ABM Design" is unavailable | Check each stage for "Unsaved changes". Select "Save DP grid" on each unfinished stage. |
| "Run" reports missing instructions | Return to the cluster. Save the drafts and select "Publish design to child agents" before locking again. |
| "Checkpoint not saved" | Check free space and write access. Select "Retry checkpoint". |
| The run page closed | Reopen "Simulation". Check "Active project" in "Project & artefacts", then open "Run". |
| "Simulation status unavailable" | Select "Retry simulation status" in "Project & artefacts". The run may still be active. |

### Recover a run

Continuing or retrying model requests can incur further charges. Use the action that matches the message.

- For a paused or interrupted simulation, select "Continue Simulation" to resume from saved progress.

  ![The arrow points to "Continue Simulation" for a paused run.](images/continue-simulation.png)

- For "Waiting for provider", check your account or restart local Ollama. Select "Retry unresolved operation" to resume.
- If the run finished but needs verification, select "Retry finalization". This checks saved results without new model calls.
- If Reflection data is missing, look for "Download diagnostic capture" or "Save diagnostic capture to Downloads". Reflection can use `reflection_signals_capture.json` only if its contents pass validation.

"Restart Simulation" and "Retry Simulation" start again from the beginning. You lose partial progress and can pay again for work already done.
