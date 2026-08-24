"""Graph state, budget accounting, and gate reports.

The state deliberately holds *paths and queues*, not content. The bible lives on
disk and the assets live in the cache; putting either into graph state would
mean checkpointing the film on every superstep.

Everything that parallel branches contribute to is an append-only list with an
additive reducer. Merging dictionaries across branches loses updates; appending
charges and reports cannot.
"""

from __future__ import annotations

import operator
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field


class Tier(str, Enum):
    """The render ladder. Each rung is approved before the next is paid for."""

    STORYBOARD = "storyboard"
    ANIMATIC = "animatic"
    FINAL = "final"

    @property
    def rank(self) -> int:
        return {Tier.STORYBOARD: 0, Tier.ANIMATIC: 1, Tier.FINAL: 2}[self]

    def includes(self, other: "Tier") -> bool:
        return self.rank >= other.rank


class Charge(BaseModel):
    """One unit of spend, attributed to the node that incurred it.

    Recorded as an append-only fact rather than a running total, so two shots
    rendering in parallel cannot clobber each other's accounting.
    """
    model_config = ConfigDict(extra="forbid")

    node: str
    subject: str = ""
    unit: Literal["gpu_seconds", "api_tokens", "wall_seconds", "requests"]
    amount: float = 0.0
    usd: float = 0.0


class Budget(BaseModel):
    """Caps, not counters. The Showrunner halts rather than silently overrunning.

    Enforcement is per shot per branch, so a cap can be overshot by at most the
    work already in flight when it trips -- roughly one shot per parallel scene.
    Exact enforcement would mean serialising the render, which costs far more
    than the overshoot.
    """
    model_config = ConfigDict(extra="forbid")

    max_usd: float = 0.0            # zero means: refuse anything that costs money
    max_gpu_seconds: float = 3600.0
    max_attempts_per_shot: int = 3

    def exceeded_by(self, charges: list[Charge]) -> str | None:
        spent_usd = sum(charge.usd for charge in charges)
        spent_gpu = sum(c.amount for c in charges if c.unit == "gpu_seconds")
        if spent_usd > self.max_usd:
            return f"spend ${spent_usd:.2f} exceeds cap ${self.max_usd:.2f}"
        if spent_gpu > self.max_gpu_seconds:
            return f"gpu {spent_gpu:.0f}s exceeds cap {self.max_gpu_seconds:.0f}s"
        return None


class GateReport(BaseModel):
    """A gate is a number with a threshold and a defined action on failure.

    "An agent reviews the output" is not a gate: a model asked whether something
    looks good will say yes. Every field here exists so a failure is actionable
    rather than merely recorded.
    """
    model_config = ConfigDict(extra="forbid")

    gate: str
    subject: str
    metric: str
    value: float
    threshold: float
    passed: bool
    attempt: int = 1
    action: str = ""
    at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def margin(self) -> float:
        return round(self.value - self.threshold, 4)

    def __str__(self) -> str:
        verdict = "pass" if self.passed else "FAIL"
        return (
            f"[{verdict}] {self.gate}/{self.subject} "
            f"{self.metric}={self.value:.3f} vs {self.threshold:.3f}"
            + (f" -> {self.action}" if not self.passed else "")
        )


class Escalation(BaseModel):
    """A subject that exhausted its retries. Cheaper to ask than to keep paying."""
    model_config = ConfigDict(extra="forbid")

    subject: str
    stage: str
    attempts: int
    last_report: GateReport | None = None
    suggestion: str = ""


class Approval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gate: str
    approved: bool
    by: str = "human"
    note: str = ""
    at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Produced(BaseModel):
    """One asset that passed its gate and was committed."""
    model_config = ConfigDict(extra="forbid")

    subject: str
    stage: str
    path: str
    cache_key: str
    cached: bool = False
    meta: dict[str, Any] = {}


def _last(current: Any, incoming: Any) -> Any:
    """Last write wins, for scalars a single branch owns."""
    return current if incoming is None else incoming


class RunState(TypedDict, total=False):
    """What the graph carries between nodes.

    Paths and queues only. Anything append-only is reduced with `operator.add`
    so parallel scene branches merge without losing each other's work.
    """

    run_dir: str
    bible_path: str
    cache_path: str
    tier: str
    budget: Budget

    scene_ids: list[str]
    # Carried by a Send payload into one scene branch.
    scene_id: str
    # Contributed by parallel scene branches.
    produced: Annotated[list[Produced], operator.add]
    reports: Annotated[list[GateReport], operator.add]
    charges: Annotated[list[Charge], operator.add]
    escalations: Annotated[list[Escalation], operator.add]
    notices: Annotated[list[str], operator.add]

    approvals: Annotated[dict[str, Approval], lambda a, b: {**(a or {}), **(b or {})}]
    halted: Annotated[str | None, _last]
    final_cut: Annotated[str | None, _last]


def new_state(
    *,
    run_dir: str,
    bible_path: str,
    cache_path: str,
    tier: Tier = Tier.STORYBOARD,
    budget: Budget | None = None,
) -> RunState:
    return RunState(
        run_dir=run_dir, bible_path=bible_path, cache_path=cache_path,
        tier=tier.value, budget=budget or Budget(),
        scene_ids=[], produced=[], reports=[], charges=[], escalations=[],
        notices=[], approvals={}, halted=None, final_cut=None,
    )


def spend_summary(charges: list[Charge]) -> dict[str, float]:
    summary: dict[str, float] = {"usd": 0.0}
    for charge in charges:
        summary["usd"] += charge.usd
        summary[charge.unit] = summary.get(charge.unit, 0.0) + charge.amount
    return {key: round(value, 3) for key, value in summary.items()}
