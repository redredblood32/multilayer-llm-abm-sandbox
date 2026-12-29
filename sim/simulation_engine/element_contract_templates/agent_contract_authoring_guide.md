# Agent Prompt and Grounding Authoring Guide

Sources of truth:

- `simulation_engine/interface_designs/interface_v0.0004_1.py`
- `simulation_engine/sub_agents/agent_prompt_design.py`
- `simulation_engine/sub_agents/agent_main.py`
- `simulation_engine/runtime/simulation_engine_v1_active_dev.py`

The current Agent does not consume a legacy `# Prompt / # Profile / # Task`
Markdown contract. It uses one strict prompt-design descriptor plus separate
structured grounding fields.

## Agent descriptor

```json
{
  "profile": {
    "warning trust": "high"
  },
  "pathways": null,
  "self_termination_access": false,
  "agent_prompt_design": {
    "schema_version": "simulation_agent_prompt_design.v3",
    "task_planner_instructions": "Select the current color branch.",
    "responder_instructions": "Act as a cautious resident.",
    "authored_task": "The complete conditional task catalogue.",
    "authored_items": [
      {
        "item_id": "A1",
        "kind": "question",
        "text": "Will you take the recommended protective action?",
        "authored_subitem_ordinal": 1,
        "outcome_contract": {
          "mode": "catalogue",
          "options": [
            {"key": "ACT", "label": "Take the action"},
            {"key": "NO_ACT", "label": "Do not take the action"}
          ]
        }
      }
    ]
  }
}
```

Rules:

- `profile` is a required non-empty JSON object.
- `pathways` is optional and may be `null`, `[]`, or a validated pathway list.
- All three prompt-design strings are required and non-empty.
- `authored_items` is a required non-empty list of indivisible authored work.
- Extra prompt-design fields and legacy Agent contracts are rejected.
- `self_termination_access` defaults to false. Disabled prompt designs must
  omit `termination_condition`; enabled designs require it as a non-empty
  researcher-authored string.

## Atomic authored items and outcomes

Each item must contain exactly:

- `item_id`: a unique `A1..AN` identifier;
- `kind`: `question` or `task`;
- `text`: the exact non-empty indivisible authored text;
- `authored_subitem_ordinal`: a positive integer;
- `outcome_contract`: exactly `mode` and `options`.

An outcome contract uses either `catalogue` or `open_response`. Catalogue
options have unique uppercase keys matching `[A-Z][A-Z0-9_]{0,63}` and unique
non-empty labels. Keys must not collide with evidence vocabulary such as `M1`,
`L1`, `V1`, `P1`, or `SURR1`. Open response uses exactly:

```json
{
  "mode": "open_response",
  "options": [
    {"key": "OPEN_RESPONSE", "label": "Open response"}
  ]
}
```

These items and outcome contracts are stable Reflection comparison units. The
Task Planner may select and order them but cannot split, merge, rewrite, or
answer them.

## Task Planner Agent tab

Author only private task-selection and task-adjustment instructions. These
instructions may use the frozen current snapshots and validated decisions from
the immediately preceding decision point to select applicable authored work.
They must not answer tasks, select an action for the simulated Agent, or invent
work outside `authored_task`.

The full authored catalogue is visible to the Task Planner. Inactive branches
must not reach the Responder.

## Simulation Agent tab

The tab owns:

1. Agent Behaviour Instructions.
2. Profile Variables and Values.
3. Optional Pathways.
4. Authored Agent Task.
5. Atomic Authored Items.

The behavior instructions define how the simulated Agent weighs choices,
expresses uncertainty, obeys domain constraints, and formats its answer.
The Responder sees these instructions but never sees the Task Planner's private
routing text or the inactive authored catalogue.

## Tool Planner Agent tab

This tab appears when you enable Self-Termination Access. Give the Agent one clear condition for ending its participation permanently. The Tool Planner checks the condition once against the completed responses for the turn. If the evidence is ambiguous, the Agent continues.

A failed response, a memory entry, a snapshot or the absence of an outgoing message cannot satisfy the condition on its own.

## Runtime flow

```text
full authored task + private routing rules + frozen routing context
→ Task Planner
→ selected T1...TN
→ sequential grounding and narration
→ completed response bundle
→ one global Tool Planner
→ Tool Execution
→ ordinary runtime-owned authorization and docking
→ optional processor-owned self-termination
```

Profile, pathways, typed Memory, and surroundings remain structured context.
They are not concatenated into a legacy contract. The runtime preserves the
host boundary for sender assignment, route authorization, broadcast expansion,
landing, counters, and lifecycle state.

## Saving Agent designs

Use `simulation_agent_prompt_design.v3` for new designs. Open and save existing v2 designs again to update them.

Applying an Agent prompt design through a cluster copies the shared prompt
design fields, self-termination access, and condition to the cluster's concrete
children. Every child retains its own required profile and optional pathways;
the cluster is not a new actor or a separate contract format.
