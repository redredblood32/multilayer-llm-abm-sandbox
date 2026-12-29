# Generator Contract Authoring Guide

The canonical runtime implementation is
`simulation_engine/sub_agents/generator_main.py`. Its locked orchestration
contracts are in `generator_main_contract.py`.

## Runtime flow

One Generator activation is one `dock_and_send()` invocation:

1. Freeze the researcher-authored Prompt and Task, the ordered inbound batch,
   current ABM snapshot, current network snapshot, and documents.
2. Make one operational decision.
3. Stop immediately when that decision is `no_action` and tracking is disabled.
4. Otherwise, create the complete ordered Tool Plan. A tracking-enabled
   `no_action` activation uses an empty external task list and updates only the
   authorized tracking channels.
5. Build every planned tool one by one. Each builder sees the complete semantic
   plan and the six latest successful validated tools from this activation;
   complete build records remain private in the activation memory stream.
6. After all build attempts finish, dock every successfully built tool one by
   one in plan order.
7. Settle the activation: flush the claimed inbound batch and clear the
   activation memory stream.

The Generator uses the one configured Generator LLM for all three locked
stages. Invalid stage output receives up to three backend-controlled attempts.
One failed tool build or docking attempt does not prevent later planned work.

## Researcher-authored contract

The UI contract editor owns two required sections and one dynamic optional
section:

- `# Prompt`: the Generator's behaviour, domain context, operational role,
  vocabulary, and locked runtime constraints.
- `# Task`: the Tool Planning, broadcast, and payload-content policy evaluated
  on every activation.
- `# Tracking`: emitted only when the researcher enables trend tracking,
  snapshot tracking, or both in the Tracking card. Each enabled tracker has its
  own directive.

The researcher contract does not define the internal decision, Tool Planner,
or Tool Builder system messages. It also does not select a direct/staged mode,
trace level, or retry configuration.

```md
# Prompt
## Behaviour and Domain Context
Interpret hazard information conservatively and prioritise public safety.

## Role and Operational Scope
Coordinate hazard notifications in an emergency-response simulation.

## Capabilities And Limits
Use only current visible context and reachable receivers. Do not invent hidden
state or claim that a message was delivered.

# Task
## Tool Planning Policy
When a serious visible hazard is present, notify every relevant reachable
responder. Otherwise take no outbound action.

### Broadcast Policy
Use "ALL" only when every connected receiver should receive identical content.

### Content Requirements
Include the hazard, location, severity, evidence, and recommended action.
```

Legacy `# Prompt / # Profile / # Task` Generator contracts remain readable.
Their Profile text is folded into `Behaviour and Domain Context`; newly saved
contracts never emit a Profile section.

## Persistent tracking

The Tracking card contains two access checkboxes. Enabling one opens its
required directive field. Disabling it immediately clears the directive and
removes that tracker from the compiled contract. When both are disabled, no
`# Tracking` section or runtime tracking schema is emitted.

```md
# Tracking
## Trend Tracking
Track `crime_rate` as a numerical trend.

## Snapshot Tracking
Maintain a complete JSON snapshot describing current causes, affected areas,
severity, and interpretation. Preserve the established structure unless the
tracked subject genuinely requires it to evolve.
```

The decision worker reads the preceding completed tracking result. After that
decision, the existing Tool Planner returns one `tracking_update` for each
enabled channel. The backend supplies the Decision Point, applies the
deterministic tracker, and makes the result available to the next activation.
Tracking has no receiver, is never docked, and is excluded from external tool
totals.

## Memory semantics

Agents have persistent typed memory. Generators have an ordered temporary
inbox containing messages received since their preceding completed
invocation. The claimed inbox is flushed after the current invocation;
tracking persists independently.

Generator memory has distinct forms:

- `json_task["memory"]` is the pending inbound inbox: every docking record
  landed since the preceding completed activation, in arrival order. The
  activation start claims this batch atomically, messages that arrive during
  the activation wait in the next pending batch, and the claimed batch is
  flushed when the activation returns a result. If an unexpected exception
  escapes, the claimed batch is restored ahead of those later arrivals.
- `internal_memory_stream` is temporary working state for the current
  activation. It contains the decision, complete Tool Plan, ordered build
  records, compact errors, and docking outcomes. It is cleared when the
  activation reaches a terminal result.
- The optional Generator tracking toolbox is persistent for the simulation run.
  Its trend history and latest-only snapshot survive activation-memory cleanup
  and never depend on inbox state.

The LLM sees one compact attributed sentence per received docking envelope in
`inbound_memory`; arrival order is preserved and no message overwrites another.
The exact rendering is:

```text
You received a message from "citizen" (agent id: 12). Narrative: "Urgent infrastructure report". Content: {"message":"The northern bridge is closed.","severity":"high"}.

You received a message from "Generator" (generator id: 7). Narrative: "Regional service bulletin". Content: {"message":"The clinic has reached capacity."}.
```

The quoted label is the sender's Agent type for Agent senders or its runtime
element type otherwise, and the `Narrative` is always the **docking-protocol
narrative** supplied with the message — never the sender element's public
narrative. Single-item content renders as one object, multi-item content as one
compact JSON array, and an empty narrative omits the `Narrative:` clause.

Under local ABM access, each unique inbound sender receives one current
personal snapshot row; Generator or unavailable senders keep an explicit null
row so no sender is silently dropped:

```json
{
  "access_scope": "sender_local_batch",
  "sender_snapshots": [
    {"sender_id": 12, "sender_kind": "agent", "snapshot": {"access_scope": "personal", "current_subgrid": {}}},
    {"sender_id": 7, "sender_kind": "generator", "snapshot": null}
  ]
}
```

The activation stream is never returned as a pipeline trace and is never
carried into the next activation.

## Tool planning and construction

The locked Tool Planner creates an ordered list like:

```json
{
  "tool_plan": {
    "tasks": [
      {
        "tool_task_id": "GT1",
        "receiver_id": "medical-agent",
        "instruction": "Build content as exactly one object with directive_type `hazard_warning`, hazard `bushfire`, priority `high`, and message `Yellow means a warning in your area.` Preserve these values exactly."
      }
    ]
  }
}
```

Each task is then converted into exactly one tool:

```json
{
  "tool": {
    "receiver_id": "medical-agent",
    "content": [
      {
        "directive_type": "hazard_warning",
        "hazard": "bushfire",
        "priority": "high",
        "message": "Yellow means a warning in your area."
      }
    ]
  }
}
```

The runtime requires the exact planned receiver and non-empty list-shaped
`content`. Optional `action_key`, `element_type`, and `narrative` fields must be
non-empty strings. `"ALL"` retains its existing identical-broadcast meaning.
Planner instructions carry the concrete content semantics and structure;
builders use up to six recent successful tools for non-conflicting consistency.
Failed builds do not enter that rolling history. Routing authorization and
receiver activity are checked during docking.

## Generator lifecycle

Generators are persistent runtime objects but are not managed by
`LifeCycleRuntime`. They do not receive lifecycle rules, activation budgets, or
post-execution lifecycle checks. The descriptor's `element_active` flag
controls scheduling eligibility, and loop or conditional Generator commands
invoke `dock_and_send()`.
