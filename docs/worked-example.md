# How did a household without a car manage to leave after a bushfire warning?

In this fictional example, you’ll give 100 households a bushfire warning and let neighbours exchange messages. Can you find a household without a car that chose to leave? Check whether a neighbour offered a lift and whether the household mentioned it.

Follow the [setup instructions](installation.md) to try the example. Each run can produce different messages and decisions.

## Step 1. Describe the households

On the home page, select "Pre-Simulation". Follow [Profile Builder](../presim/docs/user_manual/profile_builder.md) to create a project called `Bushfire Warning Study`.

An Agent represents one household. Enter `Resident` in "Agent type". Leave "Population Size (N)" at `100`. Replace the sample rows with these four.

| variable | value | proportion |
|---|---|---|
| vehicle access | has car | 0.65 |
| vehicle access | no car relies on neighbour | 0.35 |
| location | near bushland | 0.60 |
| location | away from bushland | 0.40 |

Read each pair separately. You want about 35 households without cars and about 60 near bushland. You haven't specified how many fit both descriptions.

Select "Lock Optimizer Setup". If you want to practise without a language model, stop here. You can still read the rest of the example and explore the other apps.

A language model is an AI tool that writes and reviews text. Online services receive your text and may charge from "Review viability rules" onwards. "Generate all profiles" can make many requests. For local use, download a local Ollama model first.

Follow the guide to review the rules, save the group and generate the profiles. When you see "Published", select "Download result". Open `profiles.csv` in the downloaded archive.

Find a household without a car near bushland. Look for a second household with a car and a third away from bushland. Keep their identifiers with your notes. These are three examples from the population. You may need to choose a different neighbour once you see the connections.

## Step 2. Connect neighbours

For a first run, go straight to [Network Builder](../presim/docs/user_manual/network_builder.md). Stay in the same project.

1. Select "Use data from Bushfire Warning Study". Check the population.
2. Select "Lock population".
3. Under "Connection rule", choose "No LLM — connections in both directions". Households that meet can contact each other. This rule needs no language model.
4. Select "Apply to all types". Check the rule beside `Resident`.
5. Select "Lock connection rules". Look for "LLM: Not required".
6. Keep the movement defaults and select "Lock movement".
7. Select "Continue without between-type connections". All the households belong to one group.

A completed build replaces the network available to Simulation.

8. Select "Build network". Wait for "Network build complete".

Look for a connected pair with different access to a car. If you can't find one, keep that limitation in your notes. A household can rely on a neighbour in its profile and still have no connection to a driver.

### When to add pathways

If you want to study possible responses, use [Pathway Builder](../presim/docs/user_manual/pathway_builder.md) before building the network. For example, a household might consider asking for a lift. You still need a message to show it asked.

Online generation and text comparisons can cost money. Even if you create pathways locally, Simulation uses OpenRouter to search them. To keep the first run local, use profiles alone and downloaded local models throughout.

## Step 3. Give everyone the warning

On the home page, select "Simulation". Follow [Simulation Engine](../sim/docs/user_manual/simulation_engine.md) to create a simulation project with the same name.

Importing replaces the open design. Save any work you want to keep with "Update checkpoint" first.

In "Project & artefacts", select the published network and choose "Import Network". Check the households in "Layer view".

Use the following settings as you work through the Simulation Engine guide.

| Setting | What to enter or check | Why it matters |
|---|---|---|
| "Allow sharing" | Keep it selected. | A neighbour needs to be able to send an offer. |
| "Task context" | `Your household has received a bushfire warning. Yellow means a warning in your area. Red means the fire is closer.` | Painting a tile alone does not tell the household what a colour means. |
| "Task or question text" | `Will your household leave or stay after the bushfire warning?` | Each household answers the same question. |
| "Response format" | Use "Fixed choices" with `Leave` and `Stay`. | You can group the answers by decision later. |
| "Behaviour instructions" | `Use your vehicle access, location and messages. You may ask a neighbour for a lift or offer one. Explain what influenced your decision.` | The household can explain its choice without being told which answer to give. |
| "Simulation type" | Choose "Bushfires". Paint a tile yellow at the first decision point and red at the second. | The two stages give households a chance to reconsider. |
| "Lifecycle Configuration" | Set the `Resident` "budget" for "white" to `1`. | A driver on an unpainted tile would otherwise sit out the turn. |

"Uniform Random" places households without using the `location` in their profiles. Check the map before assuming that a household near bushland was on a red tile.

Complete the locks and model settings in the guide. Check "Run storage" for at least 256 MB free on a local disk outside cloud storage.

Online models can charge for many requests from the next step. Closing the tab leaves the run going. Use "Pause Simulation" or "Cancel Simulation" to interrupt it.

Select "Run Simulation". After "Simulation complete", use "Download Reflection data" or "Save Reflection data to Downloads". Keep `reflection_signals_simulation_engine_<run_id>.json`.

## Step 4. Check the account against the records

On the home page, select "Reflection". Open the file in "Start Reflection". Follow [Reflection Engine](reflection.md) to set up "Run thematic analysis". This groups similar reasons in household answers.

With an online model, "Run selected analyses" can incur charges.

1. Open "Cohorts" in "Reflection Dashboard".
2. In "Decisions in this cohort", find the warning question. Look for households that chose to leave.
3. Under "Agent responses", find a household without a car. Read "Answer" and any "Story". Write down its exact words and the decision point.
4. From "Export", select a private folder and use "Export workbooks". Match the household across files by its identifier.

| Question | Where to check |
|---|---|
| Did the household lack a car? | Find its profile in `profiles_pathways.xlsx` or the profile download. |
| Did it choose to leave? | Check its decision in `tasks.xlsx` at that point. |
| Was there an offer before the decision? | In `interactions.xlsx`, check "Coverage" first. Look in "Relationships" for the sender and recipient. Check "Inputs" for what reached the household. |
| Did the household mention the offer? | Compare "Citations" with the words in "Answer". Check that the household described an offer, not just a hope of getting help. |

If `interactions.xlsx` is missing or coverage is incomplete, you may be unable to verify an offer. Check the household’s answer for its stated reason. A record of contact alone cannot tell you what the neighbour said.
