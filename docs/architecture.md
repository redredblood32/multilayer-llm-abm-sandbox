# System architecture

Three applications share files on your computer. Pre-Simulation builds a population of simulated people or households called Agents. Simulation records their decisions and any evidence they cite. Reflection groups the reasons they give into themes.

```mermaid
flowchart TD
    subgraph P["Pre-Simulation"]
        A[Profile Builder] -->|Profiles only| C[Network Builder]
        A --> B["Pathway Builder (optional)"]
        B -->|Profiles with pathways| C
    end
    C -->|Network| D[Simulation Engine]
    D -->|Reflection file| E[Reflection Engine]
```

## Data flow

| Component | Produces | Used by |
|---|---|---|
| [Profile Builder](#profile-builder) | Agent profiles | Pathway Builder or Network Builder |
| [Pathway Builder](#pathway-builder) | Profiles with possible responses | Network Builder and the optional profile survey |
| [Network Builder](#network-builder) | Agents and any links between them | Simulation Engine |
| [Simulation Engine](#simulation-engine) | A Reflection file containing decisions, answers and any cited evidence, when available | Reflection Engine |
| [Reflection Engine](#reflection-engine) | Themes identified in answers and their supporting passages | Dashboard and Excel workbooks |

Within a project, Network Builder uses pathways only when they match the current profiles. Otherwise, it uses profiles alone.

For a walk through the apps, see the [worked example](worked-example.md). For setup and data folders, see [Installation](installation.md).

## Pre-Simulation

Build the population in Profile Builder, optionally add pathways in Pathway Builder, then publish the network in Network Builder for Simulation to import.

### Profile Builder

Profile Builder creates a population of Agents, such as simulated people or households. For each group, you set its size, the proportion you want in each category and which combinations to exclude.

When the group reaches its requested size, the builder checks how closely the group matches your targets. If the match falls outside the allowed limits, the builder keeps sampling. If it accepts more profiles than requested, it automatically selects which ones to keep.

```mermaid
flowchart TD
    A[Group settings and rules] --> B[Sample and check candidates]
    B --> C{More accepted profiles<br/>than requested?}
    C -->|Yes| D[Keep the requested number]
    C -->|No| G[Keep all accepted profiles]
    D --> E[Write profile descriptions]
    G --> E
    E --> F[Save all groups together]
```

| Operation | What it does | Code location |
|---|---|---|
| Prepare the group | The builder loads the group settings and rules that exclude certain combinations of categories. | [`runner.py`](../presim/pre_simulation/profile_builder/headless/runner.py) → `build_order_run_controller()` |
| Sample candidates | The builder draws a combination of categories. It can favour categories that are below their targets. | [`engine.py`](../presim/pre_simulation/profile_builder/optimization/engine.py) → `compute_value_weights()` → `sample_path()` |
| Check candidates | A language model checks the combination against your instructions. The builder counts accepted profiles towards the group targets. | [`stage_one_optimizer_algo.py`](../presim/pre_simulation/profile_builder/optimization/stage_one_optimizer_algo.py) → `step()` |
| Check the group | The builder compares the group size and category proportions with your targets to decide whether to keep sampling. | [`engine.py`](../presim/pre_simulation/profile_builder/optimization/engine.py) → `evaluate_termination()` |
| Select profiles | The builder balances variety with how closely the selected profiles match the target proportions. | [`stage_two_optimizer_algo.py`](../presim/pre_simulation/profile_builder/optimization/stage_two_optimizer_algo.py) → `advance_selector()` |
| Write descriptions | A language model adds descriptive detail to each Agent’s profile. | [`agent.py`](../presim/pre_simulation/profile_builder/agents/agent.py) → `BuilderAgent.build_profile_batch_async()` |
| Check completion | If any group fails or has too few profiles, the builder withholds the entire new population. | [`order_scheduler.py`](../presim/pre_simulation/profile_builder/orchestration/order_scheduler.py) → `advance_profile_order_batch()` |
| Save the population | The builder combines the groups and makes the profiles available to other builders in the project. | [`store.py`](../presim/pre_simulation/profile_builder/storage/store.py) → `save_profile_order_batch()`<br>[`runner.py`](../presim/pre_simulation/profile_builder/headless/runner.py) → `publish_profile_batch()` |

Once every group is complete, the project stores the profiles in `agent_grounding_manifest.json.gz`. Pathway Builder reads this file to add pathways. Network Builder reads the profiles directly unless Pathway Builder has added pathways to this version of the population.

### Pathway Builder

Pathway Builder adds possible responses to each Agent’s profile. A pathway describes what an Agent might consider doing. The Agent makes its decisions during simulation.

The builder works with one Agent type at a time. It starts by considering pairs of profile variables, such as vehicle access and location. This is a pathway depth of two.

During calibration, the builder tests a varied sample of profiles to see how many variables are worth considering together. The sample stays in the population. The builder uses every tested depth for the remaining profiles of that type.

```mermaid
flowchart TD
    A[Read the current profiles] --> B[Choose a sample for one Agent type]
    B --> C[Start with pairs of variables]
    C --> D[Generate and compare pathways for the sample]
    D --> E{Try a greater depth?}
    E -->|Yes| F[Try groups with one more variable]
    F --> D
    E -->|No| G[Use all tested depths for any remaining profiles of this type]
    G --> H[Remove repetition for each Agent]
    H --> I{Another Agent type?}
    I -->|Yes| B
    I -->|No| J[Save profiles with pathways]
```

| Operation | What it does | Code location |
|---|---|---|
| Find profiles | The project supplies the current population from Profile Builder. | [`models.py`](../presim/pre_simulation/shared/project_manager/models.py) → `resolve_pathway_source()` |
| Choose profiles for calibration | The builder selects varied profiles to test how many variables to consider together. | [`calibration_profiles.py`](../presim/pre_simulation/pathway_builder/algorithms/calibration_profiles.py) → `select_calibration_profiles()` |
| Group variables | At each depth, the builder chooses groups of variables and reuses those groups across profiles of the same type. | [`execution_runtime.py`](../presim/pre_simulation/pathway_builder/orchestration/execution_runtime.py) → `_ensure_current_depth_sample()` |
| Generate pathways | A language model uses the Agent’s values for each group and your instructions to suggest possible responses. | [`pathway_builder_agent.py`](../presim/pre_simulation/pathway_builder/agents/pathway_builder_agent.py) → `execute_pathway_agent_pack()` or `execute_pathway_agent_pack_async()` |
| Set the depth limit | Calibration stops at the maximum depth. From depth three, the builder tracks the share of pathways kept after similarity checks. It stops early if that share stays below the threshold for the specified number of consecutive depths. | [`execution_runtime.py`](../presim/pre_simulation/pathway_builder/orchestration/execution_runtime.py) → `_record_depth_permission()`<br>[`depth_stopping.py`](../presim/pre_simulation/pathway_builder/algorithms/depth_stopping.py) → `decide_novelty_permission()` |
| Cover the remaining profiles | The builder generates pathways for the other Agents from depth two through the last depth tested. | [`execution_runtime.py`](../presim/pre_simulation/pathway_builder/orchestration/execution_runtime.py) → `_advance_durable_depth_reduction()` → `_queue_durable_after_generation_depth()` |
| Remove repetition | For each Agent, the builder compares pathways across all depths and removes redundant responses. | [`execution_runtime.py`](../presim/pre_simulation/pathway_builder/orchestration/execution_runtime.py) → `_advance_durable_audit_elimination()` |
| Save the population | Once all Agent types are complete, the builder saves a separate copy of the profiles with their pathways. | [`execution_runtime.py`](../presim/pre_simulation/pathway_builder/orchestration/execution_runtime.py) → `publish_pathway_order_batch()` |

Network Builder reads this copy of `agent_grounding_manifest.json.gz` when it matches the current Profile Builder population.

The optional profile survey asks selected Agents questions with or without their pathways. In [`runner.py`](../presim/pre_simulation/pathway_builder/survey/runner.py), `SurveyRuntime.run()` records survey answers separately from simulation decisions.

### Network Builder

Network Builder determines which Agents can communicate through the network. An encounter means two Agents have met on the grid. A link gives one Agent a way to reach another during simulation.

Connection rules apply within an Agent type or between two types. When both Agents are active, a link from A to B lets A choose B as a contact. For B to contact A through the network, B needs a link back to A.

```mermaid
flowchart TD
    A[Load profiles and any matching pathways] --> B{Any active connection rules?}
    B -->|No| C[Keep all Agents without links]
    B -->|Yes| D[Place participating Agents on the grid]
    D --> E[Record first meetings at placement and during movement]
    E --> F{Which rule applies to the pair?}
    F -->|Fixed| G[Link in the specified directions]
    F -->|Model| H[Keep links the language model accepts]
    G --> I[Keep all Agents, including those without links]
    H --> I
    C --> J[Save the network for simulation]
    I --> J
```

| Operation | What it does | Code location |
|---|---|---|
| Find the population | The project uses pathways only if they belong to the current profiles. Otherwise, it supplies the profiles alone. | [`models.py`](../presim/pre_simulation/shared/project_manager/models.py) → `resolve_network_source()` |
| Check an uploaded population | As an alternative to the project population, the builder can validate a file from Profile Builder or Pathway Builder. | [`interface_network_toolbox.py`](../presim/pre_simulation/network_builder/interface_network_toolbox.py) → `eval_uploaded_grounding_manifest()` |
| Identify active rules | The builder checks which Agent types and pairs of types allow connections. | [`execution_runtime.py`](../presim/pre_simulation/network_builder/runtime/execution_runtime.py) → `active_network_scopes()` |
| Export without links | If all types use "No network" and no between-type rule is active, the builder exports every Agent without links. | [`interface_network_toolbox.py`](../presim/pre_simulation/network_builder/interface_network_toolbox.py) → `_export_standalone_population()` |
| Record encounters | Agents meet in the same cell or neighbouring cells, including diagonals. The builder records only the first meeting, even if it happens before movement starts. | [`network_sandbox_v0_0001.py`](../presim/pre_simulation/network_builder/runtime/network_sandbox_v0_0001.py) → `_detect_meetings()` → `_register_meeting_pair()`<br>Between types → `_detect_bottom_to_top_encounters()` |
| Stop movement | A target can be the share of possible pairs that have met. Movement stops at the target or step limit, or immediately if no pairs are possible. | [`network_sandbox_v0_0001.py`](../presim/pre_simulation/network_builder/runtime/network_sandbox_v0_0001.py) → `NetworkSandbox.run_movement()` and `InterLayerOrderExecutor.run()` |
| Apply a fixed rule | Within one type, each pair that meets gets links in both directions. Between types, links follow the chosen direction. | [`network_sandbox_v0_0001.py`](../presim/pre_simulation/network_builder/runtime/network_sandbox_v0_0001.py) → `_finalize_no_llm_layer_result()` and `InterLayerOrderExecutor._build_result()` |
| Apply a language model rule | The model checks each proposed link against the connection rule. The builder adds only the links the model accepts. | [`network_sandbox_v0_0001.py`](../presim/pre_simulation/network_builder/runtime/network_sandbox_v0_0001.py) → `_execute_llm_prompt_jobs()` → `_finalize_deferred_layer_result()` or `InterLayerOrderExecutor._build_result()` |
| Assemble the network | The builder combines the Agents, their profiles, any pathways and the links in one file. | [`handoff_export.py`](../presim/pre_simulation/network_builder/handoff_export.py) → `export_sequential_network_result()` |
| Save the network | The builder saves the network and a separate report in the project, even when there are no links. | [`runner.py`](../presim/pre_simulation/network_builder/headless/runner.py) → `run_network_build()`<br>For export without a build, [`interface_network_toolbox.py`](../presim/pre_simulation/network_builder/interface_network_toolbox.py) → `_publish_network_project_result()` |

[Simulation Engine](../sim/simulation_engine/shared/pre_simulation_project_reader.py) uses `load_network_publication()` to import `unified_network.json.gz` from the project. The separate file `run_report.json.gz` describes the build.

## Simulation

### Simulation Engine

The Simulation Engine combines a network with a simulation design. The network defines who can contact whom. The design places Agents on a grid of coloured areas. The colour of an Agent’s area can affect when it can act.

A decision point is one stage of the simulation. Tick 0 prepares that stage. Each tick from Tick 1 onwards runs the planned steps once. A turn is one opportunity for an Agent or Generator to act during a tick.

```mermaid
flowchart TD
    A[Prepare the simulation plan] --> B[Start a decision point]
    B --> C[Tick 0<br/>Update views and check who can act]
    C --> D[Next tick<br/>Run eligible turns in scheduled order]
    D --> E{More ticks in this stage?}
    E -->|Yes| D
    E -->|No| F[Update memory and close the decision point]
    F --> G{Another decision point?}
    G -->|Yes| B
    G -->|No| H[Check Reflection data and save the report]
```

#### From the network to the first turn

| Operation | What it does | Code location |
|---|---|---|
| Import the network | The Engine checks the selected network and loads its Agents, links and any pathways into the workspace. | [`pre_simulation_project_reader.py`](../sim/simulation_engine/shared/pre_simulation_project_reader.py) → `load_network_publication()`<br>[`project_network_loader.py`](../sim/simulation_engine/interface_designs/project_network_loader.py) → `replace_project_network_session()` |
| Keep a design checkpoint | A checkpoint preserves the design settings so you can return to an unfinished design. | [`authoring_checkpoint_service.py`](../sim/simulation_engine/interface_designs/authoring_checkpoint_service.py) → `capture_checkpoint()` → `save_checkpoint()` |
| Prepare the plan | The Engine combines the network, grid, tasks, execution order and language model settings into one plan. | [`interface_v0.0004_1.py`](../sim/simulation_engine/interface_designs/interface_v0.0004_1.py) → `build_step_0_plan()` |
| Start the simulation | The Engine saves the plan. A separate process uses it to run the simulation. | [`api.py`](../sim/simulation_engine/headless/api.py) → `start_simulation_run()`<br>[`runner.py`](../sim/simulation_engine/headless/runner.py) → `run_simulation_attempt()` |
| Open a decision point | At Tick 0, the Engine applies scheduled colour changes and refreshes grid and network views. It then checks which Agents can act. | [`simulation_engine_v1_active_dev.py`](../sim/simulation_engine/runtime/simulation_engine_v1_active_dev.py) → `_apply_dp_hooks()` → `_run_dp_boundary_lifecycle()` |
| Check turn allowances | An Agent’s lifecycle rule sets its turn allowance. Unused turns carry over while the same rule applies. | [`life_cycle_engine.py`](../sim/simulation_engine/runtime/life_cycle_engine.py) → `calculate()` |
| Follow the schedule | The Engine runs each step in order. For scheduled turns, it checks which participants are active. | [`simulation_engine_v1_active_dev.py`](../sim/simulation_engine/runtime/simulation_engine_v1_active_dev.py) → `_run_tick()` → `_execute_step()` → `_step_element_cycle()` |
| Coordinate groups | If the design groups participants into structures, each structure follows its own plan. The Engine waits for all participating structures before continuing. | [`simulation_engine_v1_active_dev.py`](../sim/simulation_engine/runtime/simulation_engine_v1_active_dev.py) → `_step_structure_section()` |

#### Inside a tick

Agents and Generators take separate turns. A Generator monitors conditions and can send information to Agents.

For example, Agent A can answer two questions in one turn and send one message to Agent B. If B receives the message and qualifies under the conditional rule, B can take a follow-up turn in the same tick.

| Operation | What it does | Code location |
|---|---|---|
| Limit what an Agent sees | Grid access determines which areas the Agent sees. Exposure rules control which profile details it sees about its neighbours. | [`simulation_engine_v1_active_dev.py`](../sim/simulation_engine/runtime/simulation_engine_v1_active_dev.py) → `_build_observer_abm_payload()`<br>[`simulation_engine_v1_active_dev.py`](../sim/simulation_engine/runtime/simulation_engine_v1_active_dev.py) → `_build_prompt_network_snapshot()` |
| Choose tasks | The Task Planner selects and orders questions and tasks from the Agent’s instructions. | [`agent_task_planner.py`](../sim/simulation_engine/sub_agents/agent_task_planner.py) → `plan_task()` |
| Find relevant information | The Decomposition Agent selects relevant profile details and can search the Agent’s pathways for information about the task. | [`agent_decomposition.py`](../sim/simulation_engine/sub_agents/agent_decomposition.py) → `decompose_and_retrieve()` |
| Answer each task | The Responder can use memory, relevant evidence and earlier answers from this turn. It checks the citations for each answer. | [`agent_main.py`](../sim/simulation_engine/sub_agents/agent_main.py) → `run_agentic_generation()`<br>[`agent_responder.py`](../sim/simulation_engine/sub_agents/agent_responder.py) → `generate_response()` |
| Prepare actions | After the Agent answers, the Tool Planner groups any actions required. The Tool Execution Agent prepares each action. | [`agent_tool_planner.py`](../sim/simulation_engine/sub_agents/agent_tool_planner.py) → `generate_plan()` → `execute_plan()`<br>[`agent_tool_execution.py`](../sim/simulation_engine/sub_agents/agent_tool_execution.py) → `execute()` |
| Run a Generator turn | On its own turn, a Generator uses observations, messages and instructions to decide whether to communicate. | [`generator_main.py`](../sim/simulation_engine/sub_agents/generator_main.py) → `_generate_tools()` |
| Deliver messages | The Engine attempts delivery to each intended recipient and returns the result to the sender. | [`simulation_engine_v1_active_dev.py`](../sim/simulation_engine/runtime/simulation_engine_v1_active_dev.py) → `Docking_procedure()` |
| Count an Agent’s turn | An Agent uses one turn from its allowance even if the attempt fails. An Agent with no turns left becomes inactive. | [`life_cycle_engine.py`](../sim/simulation_engine/runtime/life_cycle_engine.py) → `consume_execution()` |
| Check for follow-up turns | After delivery, the scheduler checks whether the recipient is eligible and matches the next stage of a conditional rule. | [`conditional_execution_scheduler.py`](../sim/simulation_engine/runtime/conditional_execution_scheduler.py) → `next_requests_after_execution()` |

#### Memory and outputs

| Operation | What it does | Code location |
|---|---|---|
| Remember events | Each Agent records incoming messages, its own decisions and the results of outgoing messages. | [`agent_memory.py`](../sim/simulation_engine/sub_agents/agent_memory.py) → `append_event()` |
| Record decisions | When Reflection capture is enabled, the Engine collects each Agent’s tasks, answers and cited evidence. | [`reflection_ingestion_collector.py`](../sim/simulation_engine/runtime/reflection_ingestion_collector.py) → `record_agent_execution()` |
| Update memory | After the last tick, each Agent saves its final grid view. If memory exceeds its limit, the Engine can summarise older decision points. | [`agent_memory.py`](../sim/simulation_engine/sub_agents/agent_memory.py) → `finalize_decision_point()` → `_compact_completed_decision_points()` |
| Save progress | For resumable runs, the Engine saves its state after each decision point. It can restore the latest saved state after an interruption. | [`controller.py`](../sim/simulation_engine/continuation/controller.py) → `commit_dp_barrier()`<br>[`controller.py`](../sim/simulation_engine/continuation/controller.py) → `restore_or_start()` |
| Advance the simulation | The Engine repeats the schedule for each remaining decision point, starting with that point’s grid changes. | [`simulation_engine_v1_active_dev.py`](../sim/simulation_engine/runtime/simulation_engine_v1_active_dev.py) → `processor.run()` → `_run_decision_point()` |
| Check the outputs | The Engine validates the decision records for Reflection and checks the simulation report. | [`reflection_ingestion_collector.py`](../sim/simulation_engine/runtime/reflection_ingestion_collector.py) → `finalize()`<br>[`runner.py`](../sim/simulation_engine/headless/runner.py) → `verify_success_output()` |

A simulation can finish with a report even if its decision records are incomplete.

- `run_report_simulation_engine_<run_id>.json` summarises completed ticks, actions and errors.
- `reflection_signals_simulation_engine_<run_id>.json` gives Reflection Engine the tasks, answers and cited evidence. This file is available only when the decision records pass validation.

## Reflection

### Reflection Engine

Reflection Engine reads the tasks, answers and cited evidence in `reflection_signals_simulation_engine_<run_id>.json`. It groups the reasons Agents cite into themes and links each theme to the passages that support it.

```mermaid
flowchart TD
    A[Read the Reflection file] --> B[Label the evidence Agents cite]
    B --> C[Group similar labels into themes]
    C --> D[Save theme measurements]
    D --> E[Compare choices in the dashboard]
    E --> F[Trace a choice to the answer and cited evidence]
    D --> G[Export Excel workbooks]
```

#### Thematic analysis

| Operation | What it does | Code location |
|---|---|---|
| Identify the source | The Engine checks an uploaded file or opens a local import of the simulation records. | [`sources.py`](../reflection_engine/Reflection_engine_main/analysis_launch/sources.py) → `upload_source()`<br>or [`sources.py`](../reflection_engine/Reflection_engine_main/analysis_launch/sources.py) → `imported_source()` |
| Label evidence | An optional codebook assigns predefined labels to evidence it recognises. A language model labels the remaining passages. | [`labelling_codebook.py`](../reflection_engine/Reflection_engine_main/labelling_codebook.py) → `LabellingCodebook.route()`<br>[`agent_atomic_labeler.py`](../reflection_engine/Reflection_engine_main/llm_agents/agent_atomic_labeler.py) → `label_batch()` or `label_batch_async()` |
| Group themes | For each Agent type, the Engine groups similar labels into themes. | [`hierarchical_consolidator.py`](../reflection_engine/Reflection_engine_main/processing/hierarchical_consolidator.py) → `consolidate()` or `consolidate_async()` |
| Record theme presence | The Engine records which themes appear in each answer and keeps the evidence supporting each theme. | [`reflection_measurement.py`](../reflection_engine/Reflection_engine_main/reflection_measurement.py) → `_build_profiles()` |
| Save the measurements | The Engine stores the results so the dashboard can reopen them without repeating the analysis. | [`reflection_run_store.py`](../reflection_engine/Reflection_engine_main/reflection_run_store.py) → `promote_measurement_execution()` |

A recorded absence means the Engine assessed the answer and found no evidence of that theme. A missing measurement means the Engine could not determine whether the theme was present.

#### Dashboard and exports

A cohort is a group of answers you can compare. Filtering the dashboard leaves the saved results unchanged.

| Operation | What it does | Code location |
|---|---|---|
| Open a result | The dashboard prepares the saved measurements for the selected Agent type. | [`builder.py`](../reflection_engine/emergence_mock/dashboard/prepared/builder.py) → `resolve()` → `build()` |
| Compare choices | The dashboard groups answers by selected context, themes or evidence and counts how often Agents chose each option. | [`cohorts.py`](../reflection_engine/emergence_mock/dashboard/prepared/cohorts.py) → `build_cohorts()` → `_decision()` |
| Trace an answer | The dashboard links a choice to the Agent’s answer, any recorded story and the passages the Agent cited. | [`cohorts.py`](../reflection_engine/emergence_mock/dashboard/prepared/cohorts.py) → `_answer()`<br>[`reader.py`](../reflection_engine/emergence_mock/dashboard/prepared/reader.py) → `render_reader()` |
| Compare labels | The dashboard shows how often labels occur together and how strongly they are associated. | [`correlations.py`](../reflection_engine/emergence_mock/dashboard/prepared/correlations.py) → `build()` |
| Export thematic results | The report includes `tasks.xlsx`, `labels.xlsx`, `profiles_pathways.xlsx` and `chart_data.xlsx`. The optional `interactions.xlsx` records contacts and citations. | [`result_export.py`](../reflection_engine/Reflection_engine_main/result_export.py) → `export_reflection_results()`<br>[`export.py`](../reflection_engine/Reflection_engine_main/interaction_export/export.py) → `export_interactions_workbook()` |

## Shared infrastructure

The three apps run separately on your computer. They exchange saved files, so each app can open results from an earlier session.

| Service | Responsibility | Code location |
|---|---|---|
| Application launcher | The launcher starts each app, checks that it responds and opens the home page. Pressing Enter or Return in the launcher window stops the three app servers. | [`start.py`](../launcher/start.py) → `main()` |
| Data storage | The installer keeps projects, settings and results separate from the application files. The launcher tells each app where to find its data. | [`install.py`](../launcher/install.py) → `link_data()`<br>[`common.py`](../launcher/common.py) → `environment()` |
| Project results | Pre-Simulation records a revision number for each builder’s published output. Simulation reads the selected network without changing the original. | [`models.py`](../presim/pre_simulation/shared/project_manager/models.py) → `publish()`<br>[`pre_simulation_project_reader.py`](../sim/simulation_engine/shared/pre_simulation_project_reader.py) → `load_network_publication()` |
| File exchange | Shared code reads plain or compressed JSON files. It finishes writing a new file before replacing the previous copy. | [`core.py`](../shared_json_io/src/shared_json_io/core.py) → `load_json()`, `atomic_write_json()`, `atomic_write_json_gzip()` |
| Progress display | All three apps use the same panel to show the current stage and progress. | [`run_progress_panel.py`](../shared_ui/run_progress_panel.py) → `render_run_progress()` |
| Background work | Long jobs run in separate processes. Closing the browser tab or stopping the app servers can leave a job running. | [Pre-Simulation](../presim/pre_simulation/shared/worker_runtime/process_manager.py) → `launch_detached_worker()`<br>[Simulation](../sim/simulation_engine/headless/process_manager.py) → `launch_simulation_worker()`<br>[Reflection](../reflection_engine/Reflection_engine_main/headless_worker/process_manager.py) → `launch_reflection_worker()` |
| Simulation recovery | The optional watcher can resume eligible interrupted simulations from saved progress. It respects manual pauses and cancellations. | [`watcher.py`](../sim/simulation_engine/headless/watcher.py) → `tick()` |

See [Find your data](installation.md#find-your-data) for the storage locations on Windows and Mac.

See the [user guides](../README.md#guides), [equation guides](../README.md#mathematical-implementation) and [testing instructions](testing.md).
