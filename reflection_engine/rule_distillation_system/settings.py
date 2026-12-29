"""Reproducible study declarations. Assignment keys are typed agent IDs."""
from dataclasses import dataclass, field
from collections.abc import Mapping


METHOD_VERSION = "rule_distillation.v1.2"


@dataclass(frozen=True)
class MethodSettings:
    seed: int = 5
    permutations: int = 999
    topup_permutations: int = 4999
    bootstrap: int = 2000
    topup_bootstrap: int = 5000
    refit_bootstrap: int = 2000
    stability_seeds: int = 5
    learning_draws: int = 30

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for key, value in vars(self).items() if key != "seed"):
            raise ValueError("Sampling counts must be positive integers")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.topup_permutations < self.permutations or self.topup_bootstrap < self.bootstrap:
            raise ValueError("Top-up counts must cover the initial samples")


@dataclass(frozen=True)
class Study:
    layout: str = "none"
    randomized: bool | None = None
    trait_order: tuple = ()
    assignments: tuple = ()  # records with agent_id, arm and optional decision_point
    profiles: dict = field(default_factory=dict)  # full profiles keyed by fingerprint
    focus_traits: tuple | None = None
    concept_map: dict = field(default_factory=dict)
    sender_kinds: dict = field(default_factory=dict)
    type_groups: dict = field(default_factory=dict)  # explicitly declared copy types sharing a decision
    colour_is_design: bool = False
    routed_items: tuple = ()
    assigned_items: tuple = ()
    expected: tuple | None = None  # complete roster of planned observation IDs with cohort and arm
    settings: MethodSettings = field(default_factory=MethodSettings)

    def __post_init__(self):
        if self.layout not in {"none", "between_person", "within_person"}:
            raise ValueError("Unknown design layout")
        if (self.assignments or self.colour_is_design) and self.layout == "none":
            raise ValueError("Declare the assignment unit for a designed study")
        # A within-person design compares one person's copies, so every copy needs a declared world
        # unless the ABM colour itself is the arm.
        if self.layout == "within_person" and not self.assignments and not self.colour_is_design:
            raise ValueError("A within-person design needs an arm assignment for each copy")
        for assignment in self.assignments:
            if not isinstance(assignment.get("arm"), str) or not assignment["arm"]:
                raise ValueError("A design arm must have a nonempty name")

    @classmethod
    def read(cls, value):
        if value is None or isinstance(value, cls):
            return value or cls()
        if not isinstance(value, Mapping):
            raise TypeError("study must be a Study or a mapping")
        values = dict(value)
        if isinstance(values.get("settings"), Mapping):
            values["settings"] = MethodSettings(**values["settings"])
        return cls(**values)
