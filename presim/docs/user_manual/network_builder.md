# Network Builder user guide

Use Network Builder to decide which agents can send messages to one another. Each link points from a sender to a possible recipient. A link lets a message travel in that direction. The simulation records whether anyone actually sends one.

In the [bushfire tutorial](../../../docs/worked-example.md), you’ll connect households without calling a language model. You’ll then look for a driver who could offer a lift to a household without a car.

[Build the network](#build-your-first-network) · [Inspect a pair](#step-6-check-who-could-offer-a-lift) · [Import into Simulation](#step-7-import-the-saved-network-into-simulation) · [Change the build](#change-the-build) · [Troubleshooting](#troubleshooting)

## Before you start

- Open the project you used in [Profile Builder](profile_builder.md). Keep the start window open. Refreshing or closing the tab, or switching projects before you start the build, can clear your settings.
- [Pathway Builder](pathway_builder.md) is optional. If you include pathways, Simulation will need an OpenRouter key to search them later, even if you build the network locally.
- For this exercise, use **No LLM — connections in both directions**. The default rule uses a large language model (LLM) to assess potential links. You’ll change and apply that rule in Step 3.

For a different design, see [model-based links](#use-a-language-model-to-choose-links) or [households without links](#use-households-without-links).

## Build your first network

### Step 1. Check the project and population

1. On the home page, select **Pre-Simulation**.
2. Under **Project**, choose `Bushfire Warning Study`. Check the name beside **Active:**.
3. Under **Handoffs**, check **Agent data for Network Builder**. Either **Available · profile only** or **Available · with pathways** works for this exercise.

   ![The arrow marks "Available · profile only" for Network Builder.](images/network-handoff.png)

   If you expected pathways, check whether you have published new profiles. Generate pathways again for the new population if you need them.

4. Select **Network Builder** and find **Agent population**.

### Step 2. Load and lock the households

1. Check **Project source**, **Agents** and **Pathways** before importing. The tutorial uses 100 agents.

   ![The project has 100 agents and no pathways. The button loads data from Bushfire Warning Study.](images/network-source.png)

2. Select **Use data from Bushfire Warning Study**. Wait for **Ready**.
3. Open **Preview agents**. Check the first few rows for `Resident`, `vehicle access` and `location`.

   ![The preview shows a household without a car in row 1 and the Lock population button.](images/network-preview.png)

4. Select **Lock population**. **Within-type connection rules** opens.

If **Pathways** changes to **Yes** after import, check **Handoffs** in Step 1. The imported summary can show **Yes** even for profiles alone.

Use the project population or an agent grounding manifest in JSON format. A plain CSV lets you preview rows, but **Build network** stays disabled. You do not need to upload the ZIP from either earlier builder.

### Step 3. Apply the two-way rule

1. Under **Configure**, keep **Apply to all**.
2. Change **Connection rule** from **Similarity (homophily)** to **No LLM — connections in both directions**.
3. Select **Apply to all types**. Look for **Connection rule applied**. Choosing an item in the menu alone leaves the previous rule in place.
4. Under **Assigned connection rules**, check that the `Resident` row shows the two-way rule.

   ![The two-way rule, Apply to all types and the assigned rule for Resident.](images/network-rule.png)

5. Select **Lock connection rules**. Check for **LLM: Not required**.

   ![The locked Resident rule shows LLM: Not required.](images/network-no-llm.png)

Each pair of households that meets gets two links, one in each direction. With the random movement settings below, neither car ownership nor location determines which households meet.

### Step 4. Set how households meet

Movement on this grid creates contacts before the warning. It does not describe evacuation routes.

1. Under **Within-type movement**, keep **World and zone size** at **20×20 grid, no subgrids (1 zone)**.
2. Leave **Movement** on **Random movement**.

   ![A 20×20 grid with one zone and random movement for Resident households.](images/network-movement.png)

3. Set **Stopping rule** to **Share of pairs met** and check that **Target** is `0.30`. Movement stops when at least 30% of possible pairs have met or the default limit of 10,000 steps is reached, whichever comes first.

   ![The stopping rule is Share of pairs met and the target is 0.30.](images/network-stop.png)

4. Select **Lock movement**.
5. Under **Between-type connections**, select **Continue without between-type connections**. All households belong to one type, so the section says **Not applicable**. You still need to select the button.

   ![The Continue without between-type connections button appears below Not applicable.](images/network-continue.png)

### Step 5. Build and record the revision

**Before you build**, check that **Uses LLM** says **No**. If it says **Yes**, an online provider may charge for requests. Select **Edit connection rules** and repeat Steps 3 and 4 to use the two-way rule.

A completed build replaces the network available to Simulation in this project, even if it contains no links.

1. Select **Build network** and watch the progress display.

   ![Uses LLM says No above the Build network button.](images/network-build.png)

   To stop early, select **Cancel build** before publication begins. There is no pause option. Cancelling leaves the previously published network in place.

2. Wait for **Network build complete** and check the number of connections.

   ![The tutorial build saved 2,970 directed connections to the project.](images/network-complete.png)

   The screenshot shows 2,970 connections. With two links per pair, that means 1,485 pairs met. Your total may differ.

3. Under **Network results**, look for **Build complete** and **Export ready**. Note the **Project revision** so you can select the same network in Simulation.

   ![The results show Project revision 1 and Export ready. The Resident card says Viewing.](images/network-results.png)

### Step 6. Check who could offer a lift

1. Under **Within-type networks**, select **View** on the `Resident` card if it does not already say **Viewing**.
2. Select **Play** or drag the replay slider to see when households met. The graph beside the grid shows the finished network. Each point is a household.

   ![The replay controls sit beside the finished network.](images/network-replay.png)

3. In **Agent details**, find a household with `no car relies on neighbour` and `near bushland`. Record its `agent_id`. In the screenshot, household `1` needs a lift and household `0` has a car.

   ![The Resident profiles identify households 1 and 0.](images/network-agents.png)

4. Hover over a point to see its `agent_id`. Follow a line to another household and check its profile for `has car`.
5. Hover over the middle of the line to check the direction. Here, `1 -> 0` means household `1` can contact household `0`.

   ![The highlighted line points from household 1 to household 0.](images/network-link.png)

For an offer of a lift, the driver must be able to contact the household that needs help. In this example that direction is `0 -> 1`. The two-way rule creates both links. Record both IDs for later. If you cannot find such a pair, try other households and note any gaps in the network.

### Step 7. Import the saved network into Simulation

A completed build already saves the network to the project. **Export to Simulation Engine** under **Network results** creates an extra copy.

1. Return to the home page and select **Simulation**.
2. Before switching projects or importing, select **Update checkpoint** if you need to keep the open design. A successful import replaces it without asking again.
3. Follow the [Simulation Engine guide](../../../sim/docs/user_manual/simulation_engine.md) to create or open the simulation project. Match the project name and revision. For example, **Network r1** corresponds to **Project revision 1**.

   ![The published network for Bushfire Warning Study shows revision 1 beside Import Network.](../../../sim/docs/user_manual/images/import-network.png)

4. Select **Import Network**. Look for **Project network loaded** and check the households in **Layer view**. Continue with Step 2 of the Simulation Engine guide.

## Change the build

### Try another pattern of meetings

**Edit movement** clears the between-type settings and the results on screen. After locking movement, set the between-type connections again or confirm that you want to continue without them.

- Leave **Random seed** at `0` for a new layout each time. Use the same positive whole number to repeat a starting layout.
- Raise **Target** to let more pairs meet. Raise **Maximum steps** if movement stops before it reaches the target.

### Use a language model to choose links

**Edit connection rules** clears movement, between-type settings and the results on screen. Online providers receive requests during the build and can charge again on retries. A model can reject a link even when two households have met.

1. Choose **Difference (heterophily)** to favour links between households with different characteristics.
2. Select **Apply to all types**, check the assigned rule and select **Lock connection rules**.
3. Under **LLM settings**, choose a **Provider**. For local Ollama, start the service and select **Test connection**. For OpenAI or OpenRouter, enter your private API key if needed and press Enter or Return.
4. Select **Lock provider** and choose a **Model**. For local Ollama, choose a model you have downloaded. Models marked `:cloud` or `-cloud` run online.

   ![Ollama is the provider and the selected example model is qwen3.8:27b.](images/network-model.png)

5. Select **Lock LLM settings**.

   ![Lock LLM settings appears below Concurrent requests.](images/network-lock.png)

6. Repeat Step 4 and continue to Step 5. This time, expect **Uses LLM** to say **Yes**.

### Use households without links

For a population of standalone households, choose **No network** in Step 3. Apply and lock the rule. The builder skips movement. Select **Continue without between-type connections**.

Here, **Export to Simulation Engine** replaces the project’s network with unconnected households. Select it only if you want that change. Wait for **Simulation Engine export saved**, then follow Step 7. Without links, neighbours cannot exchange messages in the tutorial.

## Troubleshooting

| What you see | What to do |
|---|---|
| **Unavailable** under **Handoffs** | Check the active project and confirm that Profile Builder has published a population. |
| **Build network** is disabled | Check the locked sections. If you uploaded a CSV, select **Change population** and load the project data. This resets connection rules, model settings, movement, between-type connections and the results on screen. |
| **Failed** or **Cancelled** | Reopen the project if needed. Fix the problem and select **Retry build** to use the same settings. Online requests may repeat. |
| No connections | Check the replay for meetings. Try a smaller grid or more steps. For model-based rules, check **LLM diagnostics** for failed requests. |
| Simulation cannot find the network | Check **Project revision** under **Network results**, then select **Refresh Networks** in Simulation. |
