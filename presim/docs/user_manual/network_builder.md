# Network Builder user guide

Network Builder connects the Agents in your population. Each link has a direction that determines who can send a message to whom.

In the fictional [bushfire example](../../../docs/worked-example.md), we want to find a household without a car connected to a neighbour with one. A link gives them a way to communicate. The simulation determines whether the neighbour offers a lift.

## Before you start

Finish [Profile Builder](profile_builder.md) first. You can include possible responses from [Pathway Builder](pathway_builder.md) or use the profiles alone.

The first build below runs on your computer without language model calls. It requires one change to the default connection rule. An LLM is a language model, an AI tool that can judge which households to connect.

Keep the start window open. Until you start the build, refreshing the tab, closing it or switching projects can clear your choices.

## Build your first network

### Step 1. Check the project

1. On the home page, select "Pre-Simulation".
2. Under "Project", choose `Bushfire Warning Study`. Check the name beside "Active:".
3. In "Handoffs", find "Agent data for Network Builder". You should see "Available · with pathways" or "Available · profile only".

   ![The arrow marks "Available · profile only" for Network Builder. This example uses profiles alone.](images/network-handoff.png)

4. Select "Network Builder". The first section is "Agent population".

If you expected pathways but see profiles alone, check whether you generated new profiles. Repeat Pathway Builder for the new population if you need those pathways.

### Step 2. Load the households

1. Under "Agent population", check "Project source", "Agents" and "Pathways". Expect `100` Agents for this example.

   ![The project has 100 Agents and no pathways. An arrow points to "Use data from Bushfire Warning Study".](images/network-source.png)

2. Select "Use data from Bushfire Warning Study". Look for "Ready".
3. Open "Preview agents". Check the first few rows for `Resident`, `vehicle access` and `location`.

   ![Arrows mark "Preview agents", the household without a car in row 1 and "Lock population".](images/network-preview.png)

4. Select "Lock population". The "Within-type connection rules" section opens.

After import, "Pathways" can show "Yes" for profiles alone. To check what the project includes, look under "Handoffs" for "Agent data for Network Builder".

You don't need a spreadsheet or ZIP file. A plain CSV upload can show a preview but won't let you build.

### Step 3. Connect households without model calls

The default, "Similarity (homophily)", uses a language model. Changing the menu alone leaves your old rule in place. Apply your choice before locking.

1. Under "Configure", keep "Apply to all".
2. Under "Connection rule", choose "No LLM — connections in both directions".
3. Select "Apply to all types". Look for "Connection rule applied".
4. Check "Assigned connection rules". The row for `Resident` should show the rule you just chose.

   ![Arrows mark the two-way rule without an LLM and "Apply to all types". The Resident row confirms the choice.](images/network-rule.png)

5. Select "Lock connection rules". Look for "LLM: Not required".

   ![The Resident rule connects households in both directions. Arrows mark "Locked" and "LLM: Not required".](images/network-no-llm.png)

With this rule, two households that meet get a link in each direction. Neither car ownership nor location determines whom they meet.

### Step 4. Let the households meet

Households move around a grid to form contacts before the warning. These movements do not represent evacuation routes.

1. In "Within-type movement", keep "World and zone size" at "20×20 grid, no subgrids (1 zone)".
2. Leave "Movement" on "Random movement".

   ![Arrows mark the 20×20 grid with one zone and "Random movement" for Resident households.](images/network-movement.png)

3. Check that "Stopping rule" is "Share of pairs met" with "Target" set to `0.30`. Movement stops once 30% of possible pairs have met or the limit of 10,000 steps is reached.

   ![Arrows mark "Share of pairs met" and a target of 0.30.](images/network-stop.png)

4. Select "Lock movement". The "Between-type connections" section appears.
5. Select "Continue without between-type connections", even if you see "Not applicable". All our households belong to one group.

   ![Arrows mark "Not applicable" and "Continue without between-type connections".](images/network-continue.png)

### Step 5. Build the network

Check that "Uses LLM" says "No". If it says "Yes", an online service may charge when you start the build. Return to Step 3 to change the rule.

A completed build replaces the network available to Simulation, even if it has no connections.

1. Select "Build network". You'll see progress on the page.

   ![The example shows "No" under "Uses LLM". Arrows mark that check and the "Build network" button.](images/network-build.png)

2. Wait for "Network build complete". Check the number of connections created.

   ![The completion message shows 2,970 connections saved to the project in this example.](images/network-complete.png)

3. Under "Network results", look for "Build complete" and "Export ready". Note the number after "Project revision" so you can recognise this network in Simulation.

   ![The example shows "Build complete", "Project revision 1" and "Export ready". The Resident card says "Viewing".](images/network-results.png)

To stop early, select "Cancel build". You can't pause a build or cancel once publication begins. Cancelling leaves an earlier published network in place.

### Step 6. Find a possible lift

1. Under "Within-type networks", select "View" if the card doesn't already say "Viewing".
2. Select "Play" to watch households meet on the grid. Use the slider beside "Play" to move through the replay.

   The graph beside the grid shows the finished network. Each point represents a household.

   ![Arrows mark "Play", the replay slider and a household on the network graph.](images/network-replay.png)

3. Open "Agent details". Find a household with `no car relies on neighbour` and `near bushland`. Note its number under "agent_id".

   In this example, household `1` needs a lift. Household `0` has a car.

   ![The first three Resident profiles. Arrows mark household 1 and the profile of household 0, which has a car.](images/network-agents.png)

4. Move the pointer over a point on the graph to check its "agent_id". Follow a line to a household with `has car`.
5. Move the pointer over the middle of the line to check both numbers. Here, `1 -> 0` shows a link from household `1` to household `0`.

   ![The arrow marks “1 -> 0” in the box over the line connecting the two households.](images/network-link.png)

The two-way rule also creates the reverse link. Each pair counts as two connections.

You may need to inspect several households. The rule links households that meet, so this particular pairing isn't guaranteed.

### Step 7. Open the network in Simulation

The build already saved your network. "Export to Simulation Engine" under "Network results" only makes an extra copy.

1. Return to the home page tab.
2. Select "Simulation".
3. Follow [Step 1 in the Simulation Engine guide](../../../sim/docs/user_manual/simulation_engine.md) to create a simulation project and import the network. Check the project name and revision before importing.

   Importing replaces the open design without asking again.

   In this example, "Network r1" matches "Project revision 1" in Step 5.

   ![Arrows mark the Bushfire Warning Study network with revision 1 and "Import Network".](../../../sim/docs/user_manual/images/import-network.png)

## Change the build

### Try another pattern of meetings

"Edit movement" clears the settings for connections between groups and the results on screen. Set those connections again after locking movement.

Leave "Random seed" at `0` for a new layout each run. Use the same positive whole number to repeat a starting layout. Increase "Target" to let more pairs meet. Increase "Maximum steps" if movement ends before reaching the target.

### Use a language model to choose links

"Edit connection rules" clears movement, connections between groups and the results on screen. You'll need to complete Step 4 again.

1. Choose "Difference (heterophily)" to favour households with different characteristics.
2. Select "Apply to all types".
3. Select "Lock connection rules". The "LLM settings" section appears.
4. Choose a "Provider". For local Ollama, select "Test connection". For OpenAI or OpenRouter, enter your API key if needed and press Enter or Return. Keep this password private.
5. Select "Lock provider".
6. Choose a "Model". For Ollama, check that you downloaded it first.

   ![The example shows "Ollama" under "Provider" and "qwen3.8:27b" under "Model".](images/network-model.png)

7. Select "Lock LLM settings".

   ![An arrow points to "Lock LLM settings" below "Concurrent requests".](images/network-lock.png)

Online builds send requests to your provider. Building again or retrying can incur more charges. The model may reject encounters, so the share of pairs connected can fall below your meeting target.

### Use households without links

Choose "No network" in Step 3. Apply and lock the rule. Movement is skipped. Select "Continue without between-type connections".

This export replaces the project's network with unconnected households.

Select "Export to Simulation Engine". Wait for "Simulation Engine export saved", then go to Step 7.

## If something goes wrong

| What you see | What to do |
|---|---|
| "Unavailable" in "Handoffs" | Select the correct project or finish Profile Builder. |
| "Build network" is disabled | Check the locked sections. If you uploaded a CSV, "Change population" resets your rules and movement. Use the project data and repeat the setup. |
| "Failed" or "Cancelled" | Reopen the project if needed. Fix the problem, then select "Retry build" for the same settings. Online requests can repeat. |
| No connections | Check the replay for meetings. Try a smaller grid or allow more steps. If you used a model, check "LLM diagnostics" for failed requests. |
| Your network is missing in Simulation | Check the project revision under "Network results". In Simulation, select "Refresh Networks". |
