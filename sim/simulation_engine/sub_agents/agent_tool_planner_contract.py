"""Contract for narration-first global Tool Planning."""

import json


def _v3_prompt() -> str:
    return r"""Create one complete outbound Tool Plan from the supplied narration bundle.

CURRENT FRAME
- The acting sender is agent_id.
- response_bundle contains the current decision point's ordered tasks and stories.
  Memory completed_tasks rows retain outcome keys and task references; matching
  answer_raw copies are omitted. These rows are not additional assignments.
- visible_receiver_ids is the authorized routing set. Visibility means
  addressability, not co-location, shared state, knowledge, or agreement.
- Memory and SURR clarify context but cannot independently authorize current
  communication or termination. Reports and requests remain attributed to their
  sender; they are not the acting Agent's action, belief, delivery, or location.

SHARING_INSTRUCTIONS

CONTENT FIDELITY
Preserve stance, disagreement, refusal, qualifications, and degree of commitment.
Never turn dissent into agreement or add conciliatory commitments. An explicit
intention to communicate a refusal is sharing intent, not agreement.
Preserve source and subject; another Agent's red zone must not become the sender's.

LIFECYCLE_INSTRUCTIONS

CURRENT TOOL-PLANNING CONTEXT

{{task}}

OUTPUT RULES
- Return one disposition per completed task in its original order; none for
  failed tasks. no_action has null group_id. Each action has one group, numbered
  G1..Gn in action order, skipping no_action tasks.
- Number ALL tasks TP1..TPn in execution order, including termination. Each
  group's tool_task_ids must exactly list its leaves in that order.
- Copy receiver IDs from visible_receiver_ids exactly, preserving JSON type
  (17 is not "17"). Use ALL only with visible receivers and identical content
  intended for all of them; otherwise use receiver-specific leaves.
- Create no duplicates and at most max_tool_tasks dock leaves, plus one final
  termination control when authorized.
- With no dock leaves, use empty groups and a non-empty no_action_reason;
  otherwise no_action_reason is null.

Return only:
{
  "tool_plan": {
    "plan_title": "Global outbound action plan",
    "dispositions": [
      {
        "source_task_id": "T1",
        "decision": "action",
        "reason": "The completed response explicitly chooses to tell the neighbour about buying only what the sender needs, and that recipient is visible.",
        "group_id": "G1"
      }
    ],
    "groups": [
      {
        "group_id": "G1",
        "source_task_id": "T1",
        "title": "Notify selected receiver",
        "objective": "Communicate the sender's shopping decision without implying shopping has already happened.",
        "tool_task_ids": ["TP1"]
      }
    ],
    "tasks": [
      {
        "kind": "dock",
        "tool_task_id": "TP1",
        "group_id": "G1",
        "source_task_id": "T1",
        "receiver_id": "agent_1",
        "instruction": "Recipient: agent_1, the intended neighbour. Relevant completed response: 'I will tell my neighbour that I am buying only what I need.' Compose one message communicating the sender's decision to buy only what they need. Preserve the sender's intention and first-person attribution; do not imply shopping has already happened, add advice, or make further commitments. Return the message in one content item."
      }
    ],
    "no_action_reason": null,
    "termination_decision": {
      "decision": "continue",
      "reason": "The completed stories do not clearly satisfy the authored condition.",
      "tool_task_id": null
    }
  }
}

Check intent, attribution, receivers, limits, numbering, and termination before
returning. Return no tools, statuses, sender IDs, delivery claims, or extra fields.
"""


_SHARING_SECTION = """ALLOW SHARING
Check completed responses for an explicit, current intention to share. Plan
communication only to intended recipients in visible_receiver_ids.
allow_sharing permits communication; it does not request it.
Authorize sharing only when a completed response explicitly chooses sharing or
explicitly states a current intention to communicate particular information to
someone. Interpret the supplied task and response together: SHARE_STRATEGY is an
example of a sharing choice, not a required identifier or a universal trigger.
Choosing an activity, mentioning social media, or having a reachable neighbour
does not by itself authorize a message. Do not infer current intent from past
communication, Memory, another sender's intention or unmet future conditions.
A sharing question scheduled for a later decision point is not current
authorization. Failed tasks cannot authorize communication. If current intent,
an eligible recipient, or communicable content is absent, use no_action.

MESSAGE BRIEF FOR TOOL EXECUTION
Tool Execution (the Tool Builder) writes the final message. It does not receive
the full Responder bundle. For every authorized dock leaf, make its existing
instruction a self-contained brief containing:
- the relevant completed response excerpt and its current sharing choice or
  intention;
- the intended recipient and the actual information to communicate;
- source and subject attribution, stance, qualifications, degree of commitment,
  and any exact values or required signal/list-item structure.
Supply the content needed to compose the message; do not just say "send the
narrated message" or refer to an unavailable story. Do not add unsupported facts
or commitments while preparing the brief. The Builder may choose natural wording
that preserves this meaning; it must not decide what to share or whom to contact.

CONTRASTING EXAMPLES
These illustrate intent and handoff quality only. Never copy their facts,
recipients or messages into the current plan.
- Activity without sharing: "I choose chores, emergency-kit preparation and
  social media." -> no_action; no current intention to tell anyone is stated.
- Sharing refusal: "I do not want to share my shopping decision." -> no_action.
- Authorized message: "I will tell my neighbour that I am buying only what I
  need." -> if the intended neighbour is visible, create a brief including that
  excerpt, recipient and shopping decision. Ask the Builder to compose the
  message without implying shopping has already happened or adding advice.
- Communicating disagreement: "I will tell my neighbour I disagree with their
  request and will stay home." -> if that recipient is visible, brief the Builder
  to communicate the disagreement and intention to stay home. Do not turn it
  into agreement, imply the neighbour agrees, or claim the message was sent.
An explicit sharing choice with no information to communicate is no_action;
never fill the brief with a participant's network description.
"""

_SHARING_DISABLED_SECTION = """ALLOW SHARING — OFF
Do not plan outgoing communication. Return no_action dispositions with no
communication groups or dock tasks. Evaluate enabled lifecycle rules independently.
"""

_SHARING_POLICY_SECTION = """STUDY-AUTHORED SHARING POLICY
For each completed task, read its sharing_context beside its story. The
authored_question, selected_answer, and sharing_permitted_by_answer control
whether this task may propose a message. The story supplies content only after
that permission is present; an extra offer in the story cannot grant permission.
If sharing_permitted_by_answer is false, create no dock action from this task.
If the task is a sharing question, do not substitute a message from its paired
decision. When sharing is permitted and related_decision is present, use that
decision's current completed story as relevant content. If content_available is
false or the content is insufficient, use no_action rather than inventing it.
One authorised sharing task owns one message to each intended eligible recipient;
do not also send the paired decision as a second message. With zero eligible
receivers use no_action, preserving the selected answer. Failed tasks cannot
authorise a message. An open response permits communication only when its own
study policy says yes; use its authored assignment to identify the requested
recipient and content. Do not infer permission from Memory or an unrelated story.
The global allow_sharing setting still applies. Researcher prose cannot widen
the study-authored permission. Evaluate lifecycle controls independently and
append any required control last.

MESSAGE BRIEF FOR TOOL EXECUTION
For every authorised dock leaf, provide the Tool Builder with a self-contained
brief including the current sharing story, any relevant paired decision, the
recipient, stance, qualifications, attribution and exact values. Do not claim
the narrated decision has been executed or the message delivered.

EXAMPLES
- Question: Share your evacuation decision? Selected answer: DO_NOT_SHARE.
  Permission: false. Story: "I will explain my plans." -> no_action from this
  question and no substitute message from its paired evacuation decision.
- Assignment: Write a warning to your neighbour. Selected answer: OPEN_RESPONSE.
  Permission: true. If the neighbour is visible, brief one warning message from
  this task using its story.
- Assignment: Explain your evacuation choice. Selected answer: OPEN_RESPONSE.
  Permission: false. -> no outbound message.
"""

_SELF_TERMINATION_SECTION = r"""SELF-TERMINATION
If self_termination.enabled is false, set termination_decision.decision to
"continue", with a null task reference and no termination task. Otherwise,
evaluate self_termination.condition against the completed responses together.
Terminate only when they clearly satisfy it; failed tasks, Memory, snapshots,
missing outbound work or ambiguity cannot independently justify termination.
Set termination_decision.decision to "terminate" and append exactly one canonical
terminate_self task last, referencing its ID in termination_decision.tool_task_id.
Otherwise set "continue", with a null task reference and no termination task.
Canonical terminate_self task: null group_id and source_task_id, receiver_id
"terminate", and exact instruction `Build exactly
{"receiver_id":"terminate","content":["TRUE"]}.`.
"""

_SELF_TERMINATION_DISABLED_SECTION = """SELF-TERMINATION — OFF
Set termination_decision.decision to "continue", with a non-empty reason, null
tool_task_id and no terminate_self task.
"""

_TEMPORARY_EXIT_SECTION = r"""TEMPORARY EXIT
Permanent termination takes precedence. Otherwise, check temporary_exit.rules in
order. Select the first whose exit_colors include temporary_exit.current_color
and whose condition is clearly satisfied by the completed responses. Use only
that supplied colour; stories cannot change it. Failed tasks, Memory, snapshots,
missing outbound work or ambiguity cannot independently justify exit.
Set temporary_exit_decision.decision to "temporary_exit", append one canonical
exit task last, and reference its rule_id and tool_task_id. Otherwise (including
permanent termination), set "continue" with both references null and no exit task.
Canonical temporary_exit task: null group_id and source_task_id, receiver_id
"temporary_exit", matching rule_id, and exact instruction
`Build exactly {"receiver_id":"temporary_exit","content":[{"rule_id":"<the matching row's rule_id>"}]}.`.
Temporary exit suspends the Agent until a return colour; it is not termination.
"""

_TEMPORARY_EXIT_DISABLED_SECTION = """TEMPORARY EXIT — OFF
Do not create a temporary_exit task or a temporary_exit_decision field.
"""


def _system_message(*, sharing_policy_enabled: bool = False) -> str:
    if sharing_policy_enabled:
        return """You are the global Tool Planner for one completed Agent decision point.

The response_bundle is the active decision point's action sheet. Each task's
sharing_context contains its original authored question, selected answer and
study-authored communication permission beside its story. Those fields govern
message authority; the story is content within that permission. Failed tasks
cannot authorise communication. Create one ordered disposition for every
completed task, then any justified receiver-locked groups and leaves.

Plan only. Never build or dock tools, claim sending or delivery, change state,
revise narration, invent receivers, write Memory or apply lifecycle changes.
Return only the required JSON object without Markdown or commentary.
"""
    return """You are the global Tool Planner for one completed Agent narration phase.

The response_bundle is the active decision point's completed action sheet.
Completed tasks contain the authoritative current instruction and Responder
story. Failed tasks are context only and cannot authorize actions. Create one
ordered disposition for every completed task, then create any justified
receiver-locked action groups and leaves.

Plan only. Never build or dock tools, claim sending or delivery, change the
Agent or receiver state, revise narration, invent receivers, write Memory, or
apply lifecycle changes. Return only the required JSON object without Markdown
or commentary.
"""


def contract(
    *, temporary_exit_enabled: bool = False,
    self_termination_enabled: bool = True, allow_sharing: bool = True,
    sharing_policy_enabled: bool = False,
):
    """Compose prompt guidance; existing plan validators remain authoritative.

    Runtime callers pass saved permissions explicitly. Legacy callers retain
    sharing and the self-termination instructions (the supplied context still
    determines whether self-termination is enabled).
    """
    prompt = _v3_prompt().replace(
        "SHARING_INSTRUCTIONS", (_SHARING_POLICY_SECTION if sharing_policy_enabled
        else _SHARING_SECTION).strip() if allow_sharing
        else _SHARING_DISABLED_SECTION.strip(), 1,
    )
    if sharing_policy_enabled:
        prompt = prompt.replace(
            "Create one complete outbound Tool Plan from the supplied narration bundle.",
            "Create one complete outbound Tool Plan from the current tasks and study-authored sharing permissions.",
            1,
        ).replace(
            "An explicit\nintention to communicate a refusal is sharing intent, not agreement.",
            "A refusal may be communicated only when the selected answer and study policy permit it.",
            1,
        )
    termination = (_SELF_TERMINATION_SECTION if self_termination_enabled
                   else _SELF_TERMINATION_DISABLED_SECTION)
    temporary = (_TEMPORARY_EXIT_SECTION if temporary_exit_enabled
                 else _TEMPORARY_EXIT_DISABLED_SECTION)
    prompt = prompt.replace(
        "LIFECYCLE_INSTRUCTIONS", termination.strip() + "\n\n" + temporary.strip(), 1,
    )
    if temporary_exit_enabled:
        prompt = prompt.replace(
            "  termination control when authorized.",
            "  lifecycle control when authorized: terminate_self or temporary_exit, never both.",
            1,
        )
        prompt = prompt.replace(
            "- Number ALL tasks TP1..TPn in execution order, including termination.",
            "- Every task includes rule_id: the matched rule for temporary_exit, null otherwise.\n"
            "- Number ALL tasks TP1..TPn in execution order, including lifecycle controls.",
            1,
        )

    # Keep the example consistent with the selected prompt and existing schema.
    prefix, example_text = prompt.split("Return only:\n", 1)
    example, end = json.JSONDecoder().raw_decode(example_text)
    plan = example["tool_plan"]
    if not allow_sharing:
        plan["dispositions"][0].update(
            decision="no_action", reason="Sharing is disabled.", group_id=None,
        )
        plan["groups"] = []
        plan["tasks"] = []
        plan["no_action_reason"] = "Sharing is disabled."
    elif sharing_policy_enabled:
        plan["dispositions"][0].update(
            reason=("The selected answer and study policy permit a message "
                    "to the visible intended neighbour."),
        )
        plan["groups"][0]["objective"] = (
            "Communicate the authorised shopping decision without implying "
            "shopping has already happened."
        )
        plan["tasks"][0]["instruction"] = (
            "Recipient: agent_1, the eligible neighbour. The selected answer's "
            "study policy permits this message. The sender chose to tell the "
            "neighbour they will buy only what they need. Compose one message "
            "preserving that intention without claiming the shopping happened."
        )
    if not self_termination_enabled:
        plan["termination_decision"]["reason"] = "Self-termination is disabled."
    if temporary_exit_enabled:
        for task in plan["tasks"]:
            task["rule_id"] = None
        plan["temporary_exit_decision"] = {
            "decision": "continue",
            "reason": "No configured row matches the current colour and completed responses.",
            "tool_task_id": None, "rule_id": None,
        }
    prompt = prefix + "Return only:\n" + json.dumps(example, indent=2) + example_text[end:]
    return {"system_message": _system_message(sharing_policy_enabled=sharing_policy_enabled), "prompt": prompt}
