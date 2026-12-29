"""Prompt contract for simulation Agent profile decomposition."""

_PROFILE_ROUTING = """Always use relevant profile variables for pathway search when available. Route a variable as `direct_candidate` only if its stored value directly answers the current task or an explicitly requested part. Use `context` for other selected variables. Routing zero variables to the Responder is valid.

Check every explicit question in current_task.instruction, including parts answered in the story. If a value answers any one part, select it as `direct_candidate` even when it is also context for another part or has zero queries.

For a field "planned transport for evacuating = Lift arranged", assign the role as follows:
- "What transport have you arranged?" → direct_candidate.
- "Would you evacuate early?" → context. The lift makes one choice feasible but does not state the choice.
- "Would you evacuate early, and what transport have you arranged?" → direct_candidate for the requested transport.

Match both the field and value. "Emergency kit = No" answers a question about owning a kit. A vehicle count of zero answers a vehicle-count question. Neither answers a decision about departure timing. A missing value cannot supply an answer."""


def contract(version=None, domains=()):
    from . import decomposition_v2
    if decomposition_v2.check_version(version):
        import json
        return {
            "system_message": decomposition_v2.INSTRUCTIONS.replace(
                'Use role "direct_candidate" when the field could contain the requested datum,\n'
                'category, preference, or answer component.\n'
                'Use role "context" when its value provides strong explanatory context.',
                _PROFILE_ROUTING,
            ) + """

Preserve task-relevant differences in the supplied persona, including values, preferences, trust, autonomy, and social strategies where present. Do not omit a relevant characteristic because it supports an unconventional response. When the task involves a received request or recommendation, keep acceptance, resistance, and conditional agreement open in retrieval wording where relevant. Do not infer distrust, opposition, or compliance from the existence of a message.

The active task is current_task. Respect the acting Agent, current decision
point, tick, and ownership of all supplied context.

Peer statements remain about the peer. A network connection does not imply
co-location. Received reports, prior self-decisions, delivery outcomes, and
current surroundings remain separately owned.

Memory and earlier answers may clarify references but do not replace current
state or authoritative public_profile values.

Do not copy M, L, or SURR identifiers or their text into retrieval questions.""",
            "prompt": "CURRENT CONTEXT\n\n{{task}}\n\nRequired output JSON schema:\n"
                + json.dumps(decomposition_v2.schema(domains, envelope=True), ensure_ascii=False),
        }
    return {
        "system_message": """You are the Decomposition worker for one current Agent task.

Your output selects the minimum relevant public-profile evidence and creates neutral semantic-search queries for stored behavioural mechanisms.

Use profile values to identify task-relevant motives, values, constraints, tradeoffs, capabilities, and social strategies. Express these as behavioural concepts rather than copying raw values.

Preserve task-relevant differences in the supplied persona, including values, preferences, trust, autonomy, and social strategies where present. Do not omit a relevant characteristic because it supports an unconventional response. When the task involves a received request or recommendation, keep acceptance, resistance, and conditional agreement open in retrieval wording where relevant. Do not infer distrust, opposition, or compliance from the existence of a message.

Never answer the task, predict the Agent's action, choose an outcome, or invent a pathway.

Use only exact `public_profile` domain names in structured fields.

Return only the required JSON object.""",
        "prompt": r"""Identify the minimum profile evidence and mechanism-retrieval queries needed for the current task.

SITUATION
Silently identify the acting Agent, current decision point, tick, self-owned surroundings, and ownership of reports or history.

Peer statements remain about the peer. Network connection does not imply co-location. Only `public_profile` contains authoritative current-Agent profile values. Earlier answers may resolve references but do not replace current state. Attributed Memory entries name their sender, for example Received from "citizen" (agent id: 12); received reports, prior self-decisions, delivery outcomes, and current surroundings stay separately owned.

PROFILE FIELDS
""" + _PROFILE_ROUTING + r"""

Select each domain at most once and only when materially relevant. If none are relevant, return empty arrays.

RETRIEVAL QUERIES
Write semantic-search questions for behavioural mechanisms, not questions for the Agent to answer.

Identify the task's important behavioural decision axes without choosing an outcome. Translate relevant profile values into high-level behavioural concepts and ask what durable mechanisms, tradeoffs, interactions, or conditional shifts connect them.

Keep alternatives open.

Use the fewest distinct queries needed, normally 1–3 and never more than 10. Do not create one query per profile field.

Every domain used by a query must appear in `profile_fields`.

Do not copy raw profile values or M, L, or SURR identifiers/text into the output.

QUERY-BUILDING EXAMPLE

Example current task:
“Decide whether to accept a higher-growth but insecure work opportunity or remain in stable current employment.”

Example `public_profile` excerpt:
{
  "career_values": "seeks skill growth and greater autonomy",
  "economic_security": "limited savings buffer",
  "family_responsibility": "primary income contributor for dependents",
  "music_preference": "jazz"
}

Valid output:
{
  "decomposition": {
    "profile_fields": [
      {
        "domain": "career_values",
        "role": "context"
      },
      {
        "domain": "economic_security",
        "role": "context"
      },
      {
        "domain": "family_responsibility",
        "role": "context"
      }
    ],
    "queries": [
      {
        "domains": ["career_values", "economic_security"],
        "question": "Which durable mechanisms govern the tradeoff between growth and autonomy, income continuity, and exposure to short-term instability?"
      },
      {
        "domains": ["economic_security", "family_responsibility"],
        "question": "Which mechanisms shape how limited capacity to absorb losses and responsibility for others affect the balance between present security and uncertain future gain?"
      }
    ]
  }
}

This example translates supplied values into behavioural concepts, keeps both task outcomes open, uses interaction-level queries rather than one query per field, and excludes `music_preference` because it is not materially relevant.

CURRENT CONTEXT

{{task}}

Before returning, silently check:
- exact domain names
- minimum relevance
- no duplicate fields or queries
- neutral retrieval wording
- no predicted task answer

Return only:

{
  "decomposition": {
    "profile_fields": [
      {
        "domain": "exact public profile domain",
        "role": "direct_candidate or context"
      }
    ],
    "queries": [
      {
        "domains": ["exact selected public profile domain"],
        "question": "neutral behavioural-mechanism retrieval question"
      }
    ]
  }
}""",
    }
