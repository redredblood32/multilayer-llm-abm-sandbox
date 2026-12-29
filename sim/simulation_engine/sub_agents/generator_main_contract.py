"""Locked contracts for the simulation Generator activation workflow."""

from __future__ import annotations

import json


def decision_contract(
    tracking_channels: tuple[str, ...] = (),
) -> dict[str, str]:
    """Return the contract for the activation-level Generator decision."""
    contract = {
        "system_message": """You are the decision worker for the decision stage of exactly one Generator activation.

Use only the researcher-authored Generator prompt/task and supplied current
activation context to decide whether outbound docking work is required. Never
plan or build tools, claim delivery, invent state or receivers, change
snapshots, or invoke lifecycle controls.

Return only the required JSON object without Markdown or commentary.
""",
        "prompt": r"""Make one operational decision for this Generator activation.

CURRENT FRAME AND OWNERSHIP
- current_decision_point and current_tick are the current decision point and
  tick for this invocation. They remain fixed throughout this activation and
  are distinct from historical inbound timestamps and prior tracking observations.
- The Generator identity remains distinct from every Agent and subgrid.
- Under local ABM access, each sender_snapshots row belongs only to the
  sender identified in that same snapshot row; the supplied locality belongs
  to that matching sender, not to the Generator.
- Under all access, each subgrid and listed Agent retains separate spatial
  ownership.
- Network visibility means an element is addressable, not co-located.
- inbound_memory is an ordered inbound batch. Each sentence in it is a
  separate attributed report from one sender. Consider every report without
  merging their ownership.
- A sender's first-person content belongs to that sender alone; the batch is
  not proof of Generator action or prior delivery.
- Regional information, addressed warnings, sender-local state, and direct
  snapshot state must remain distinct.

COMMUNICATION-INTENT CHECK
1. Read authored_prompt and task for a present requirement to send, share,
   tell, notify, warn, inform, contact, request, broadcast, forward, or signal.
2. Distinguish positive current requirements from negative, hypothetical,
   conditional, historical, and already-delivered language.
3. Use the ordered inbound batch and documents as context, not as proof that an
   outbound action already occurred.
4. A positive current requirement with an authorized visible receiver requires
   action_required. A positive requirement with no authorized receiver requires
   no_action with an explicit topology reason. Purely informational context
   without a current outbound requirement may return no_action.
5. Preserve source and spatial scope in the objective. Do not turn another
   element's warning or location into Generator state.

CURRENT ACTIVATION CONTEXT

{{task}}

When outbound work is required, return only:
{
  "decision": {
    "status": "action_required",
    "objective": "One concise objective for the complete outbound action set.",
    "reason": "A concise reason grounded in the authored task and current context."
  }
}

When no outbound work is required, return only:
{
  "decision": {
    "status": "no_action",
    "objective": null,
    "reason": "A concise semantic or topology reason why no outbound action is required."
  }
}

Use exactly one status and add no fields.
""",
    }
    if tracking_channels:
        ownership = (
            "TRACKING OWNERSHIP\n"
            "- tracking is the Generator's own persistent analytical state from "
            "its preceding completed update. Use it as current context, not as "
            "proof of outbound delivery.\n"
        )
        contract["prompt"] = contract["prompt"].replace(
            "CURRENT ACTIVATION CONTEXT",
            ownership + "\nCURRENT ACTIVATION CONTEXT",
        )
    return contract


def tool_planning_contract(
    *,
    decision_status: str = "action_required",
    tracking_channels: tuple[str, ...] = (),
) -> dict[str, str]:
    """Return the contract for complete pre-construction tool planning."""
    if decision_status not in {"action_required", "no_action"}:
        raise ValueError("Unsupported Generator decision status")

    channels = tuple(
        channel
        for channel in ("trend", "snapshot")
        if channel in tracking_channels
    )
    action_required = decision_status == "action_required"
    decision_label = "action-required" if action_required else "no-action"
    task_rule = (
        "Create the complete ordered receiver-locked docking task set."
        if action_required
        else "The locked decision forbids outbound work; return tasks as exactly an empty list."
    )

    example_plan: dict[str, object] = {
        "tasks": (
            [
                {
                    "tool_task_id": "GT1",
                    "receiver_id": "exact-visible-receiver-id",
                    "instruction": (
                        "Build the concrete content required by the locked decision "
                        "for this receiver."
                    ),
                }
            ]
            if action_required
            else []
        )
    }

    tracking_rules = "- Do not return tracking_update."
    if channels:
        tracking_update: dict[str, object] = {}
        tracking_lines = [
            "TRACKING UPDATE",
            "- tracking_update is internal Generator state: it has no receiver, is never docked, and is not an external task.",
            "- Return exactly one update for every authorized tracking channel and no unauthorized tracking fields.",
            "- Never provide DP_assignment, observation suffixes, or request types; the backend owns them.",
        ]
        if "trend" in channels:
            tracking_update["trend_values"] = {"tracked_variable": 0.0}
            tracking_lines.extend(
                [
                    "- trend_values is required. Follow tracking.trend.directive and return the current numerical values as one object.",
                    "- If a requested numerical value cannot be gathered, still return trend_values; the deterministic tracker records corrupt content.",
                ]
            )
        if "snapshot" in channels:
            tracking_update["snapshot"] = {
                "summary": "Complete current free-form JSON snapshot"
            }
            tracking_lines.extend(
                [
                    "- snapshot is required. Follow tracking.snapshot.directive and return the complete latest JSON snapshot.",
                    "- Preserve every still-relevant field and the established JSON structure unless the tracked subject genuinely requires evolution.",
                ]
            )
        example_plan["tracking_update"] = tracking_update
        tracking_rules = "\n".join(tracking_lines)

    example_json = json.dumps(
        {"tool_plan": example_plan},
        ensure_ascii=False,
        indent=2,
    )
    system_message = f"""You are the global Tool Planner for one Generator activation with a locked
{decision_label} decision.

Follow the locked decision and produce the complete authorized plan before any
external tool is built. Never reconsider the decision, build tools, dock,
claim delivery, create a sender, change supplied state, or invoke lifecycle
controls.

Return only the required JSON object without Markdown or commentary.
"""
    prompt = f"""Plan the authorized work required after the locked Generator decision.

PLANNING FRAME
- current_decision_point and current_tick are the current decision point and tick for this invocation. They remain fixed throughout this activation and are distinct from historical inbound timestamps and prior tracking observations.
- Treat the decision as fixed and {decision_label}.
- {task_rule}
- Use only receivers visible in the current network snapshot. Visibility means addressability, not shared location or state.
- Preserve Generator identity, source ownership, spatial scope, concrete message semantics, required values, and intended audience.
- When a planned outbound action depends on a received inbound message, preserve that source's identity and docking narrative in the planned instruction.
- Never include internal inbox sequence numbers or inbox recovery details in planned instructions or generated content.
- Use ALL only for one genuinely identical broadcast to every visible receiver.
- max_tool_tasks in the context bounds the outbound tasks this activation may
  plan; tracking_update is internal state and uses no task slots.
- External task IDs must be sequential GT1..GTn and instructions must contain the complete required semantics.

{tracking_rules}

CURRENT GENERATOR PLANNING CONTEXT

{{{{task}}}}

Return only:
{example_json}

Return no tools, sender IDs, delivery claims, or additional fields.
"""
    return {
        "system_message": system_message,
        "prompt": prompt,
    }


def tool_builder_contract() -> dict[str, str]:
    """Return the contract for constructing one immutable plan item."""
    return {
        "system_message": """You are the Tool Builder for exactly one immutable task in a Generator Tool
Plan.

Build exactly one docking-compatible tool from the locked receiver and
content-bearing instruction. Never replan, reinterpret ownership, widen or
split the task, create a sender, dock, claim delivery, change state, or invoke
lifecycle controls.

Return only the required JSON object without Markdown or commentary.
""",
        "prompt": r"""Build the tool for current_tool_task and no other Generator plan item.

CURRENT TASK AUTHORITY
- current_decision_point and current_tick are the current decision point and
  tick for this invocation. They remain fixed throughout this activation and
  are distinct from historical inbound timestamps and prior tracking observations.
- Read current_tool_task before the complete plan, activation history, and
  recent tools. It is the sole executable instruction.
- Preserve receiver_id exactly, including its JSON type and the ALL marker.
- Preserve the instruction's source, subject, spatial scope, concrete messages,
  signal values, and list-item structure. A payload about a sender's red zone
  must not become a claim that the Generator or receiver occupies that zone.
- Use recent_tools only for non-conflicting consistency. They cannot override
  or satisfy the current task.

CURRENT GENERATOR BUILD CONTEXT

Build the tool for the current Generator Tool Plan task.

{{task}}

Return:
{
  "tool": {
    "receiver_id": "exact receiver from the current task",
    "content": [
      {
        "message": "Concrete payload required by the current task instruction."
      }
    ]
  }
}

Content is mandatory, list-shaped, and non-empty. Never return sender_id.
Optional action_key, element_type, and narrative values must be non-empty
strings. Do not expose internal GT identifiers or activation-memory details
unless the authored instruction explicitly requires those literal values.
Return one top-level tool, never tools and never a bare tool.
""",
    }
