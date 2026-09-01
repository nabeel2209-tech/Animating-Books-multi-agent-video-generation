"""Quality gates and the retry ladder.

Generated assets are candidates until a gate passes them; only then are they
committed. The retry ladder escalates rather than merely re-rolling: a new seed,
then stronger identity conditioning, and finally a hand-off to the Director,
because reframing a shot is a directorial decision and not something a renderer
should quietly do on its own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from .state import Escalation, GateReport


class Candidate(BaseModel):
    """One generated option, not yet committed to anything."""
    model_config = ConfigDict(extra="forbid")

    path: str
    seed: int = 0
    meta: dict[str, Any] = {}


class GenParams(BaseModel):
    """Generation knobs the retry ladder is allowed to turn."""
    model_config = ConfigDict(extra="forbid")

    seed: int = 1
    adapter_weight: float = 0.70
    motion: float = 0.30
    candidates: int = 1
    extra: dict[str, Any] = {}


@runtime_checkable
class Gate(Protocol):
    name: str
    metric: str
    threshold: float
    action: str

    def evaluate(self, subject: str, candidate: Candidate, context: dict[str, Any]) -> GateReport: ...


class _BaseGate:
    name = "gate"
    metric = "score"
    threshold = 0.0
    action = ""
    higher_is_better = True

    def _report(self, subject: str, value: float, attempt: int) -> GateReport:
        passed = value >= self.threshold if self.higher_is_better else value <= self.threshold
        return GateReport(
            gate=self.name, subject=subject, metric=self.metric, value=round(float(value), 4),
            threshold=self.threshold, passed=passed, attempt=attempt,
            action="" if passed else self.action,
        )


class IdentityGate(_BaseGate):
    """Is this the same person the character sheet describes?

    The face embedding that conditioned the sampler is the same one that scores
    the result, which is what turns consistency from a hope into a measurement.

    The threshold scales with how much of the frame the face fills. Measured
    across a finished film, identity falls off with face size -- median 0.578
    where the face covers over a tenth of the frame, 0.450 between a
    twenty-fifth and a tenth, 0.419 below that. Judging a wide shot by a
    close-up's standard rejects perfectly good frames, which is exactly what
    happened to nineteen of Elena's medium-wides.

    Scaling uses the *measured* face area rather than the Director's shot size.
    Nominal size turned out not to predict it at all: in that same film a
    nominal wide averaged 7.3% face area and a close-up 9.5%, because the
    renderer only loosely honours requested framing.
    """

    name = "identity"
    metric = "face_cosine"
    action = "reseed, raise adapter weight, then reframe wider"

    # The face area at which the full threshold applies, and how far it may be
    # relaxed for a small face. The square-root falloff matches the measured
    # ratio: at 6.6% area, observed scores sat at 0.78 of the large-face
    # median, and sqrt(0.066/0.10) is 0.81.
    REFERENCE_AREA = 0.10
    MIN_SCALE = 0.55

    def __init__(self, face: Any, threshold: float = 0.45) -> None:
        self.face = face
        self.threshold = threshold

    def scaled_threshold(self, face_fraction: float) -> float:
        """The bar this frame should actually clear."""
        if face_fraction <= 0:
            return self.threshold
        scale = min(1.0, max(self.MIN_SCALE, (face_fraction / self.REFERENCE_AREA) ** 0.5))
        return round(self.threshold * scale, 4)

    def evaluate(self, subject: str, candidate: Candidate, context: dict[str, Any]) -> GateReport:
        attempt = context.get("attempt", 1)
        character_id = context.get("character_id")
        if not character_id:
            # Nobody on screen: nothing to be inconsistent about.
            return self._report(subject, 1.0, attempt)

        reference = context.get("reference")
        if reference is None:
            # Casting has not run, so there is no face to be consistent with.
            # Passing is honest here; claiming a score would not be.
            return self._report(subject, 1.0, attempt)

        measure = getattr(self.face, "measure", None)
        if measure is not None:
            vector, fraction = measure(Path(candidate.path))
        else:
            vector, fraction = self.face.embed(Path(candidate.path)), 0.0

        value = self.face.similarity(reference, vector)
        report = self._report(subject, value, attempt)
        if fraction > 0:
            # Re-decide against the threshold this frame's framing deserves.
            bar = self.scaled_threshold(fraction)
            passed = value >= bar
            return report.model_copy(update={
                "threshold": bar, "passed": passed,
                "action": "" if passed else self.action,
            })
        return report


class ArtifactGate(_BaseGate):
    """Anatomy and rendering artifacts. Zero critical defects tolerated.

    Stands in for a VLM rubric plus a hand/face detector; the local backend
    flags its own bad takes so the path is exercised without a model.
    """

    name = "artifacts"
    metric = "critical_defects"
    threshold = 0.0
    higher_is_better = False
    action = "reject; reframe to exclude hands"

    def evaluate(self, subject: str, candidate: Candidate, context: dict[str, Any]) -> GateReport:
        defects = float(bool(candidate.meta.get("bad_take")))
        return self._report(subject, defects, context.get("attempt", 1))


class DurationGate(_BaseGate):
    """A clip is never short of the audio it carries.

    Sync is a schedule, not a repair: the measured speech duration is an input
    to generation, so a mismatch here means the schedule was not honoured.
    """

    name = "duration"
    metric = "abs_error_s"
    threshold = 0.04
    higher_is_better = False
    action = "re-render at the measured duration"

    def __init__(self, tolerance: float = 0.04) -> None:
        self.threshold = tolerance

    def evaluate(self, subject: str, candidate: Candidate, context: dict[str, Any]) -> GateReport:
        expected = float(context.get("expected_duration_s", 0.0))
        actual = float(candidate.meta.get("duration_s", 0.0))
        return self._report(subject, abs(actual - expected), context.get("attempt", 1))


class SyncGate(_BaseGate):
    """SyncNet-style confidence. Below the floor, reframe instead of shipping."""

    name = "lipsync"
    metric = "lse_c"
    threshold = 6.0
    action = "fall back to cutaway framing"

    def __init__(self, threshold: float = 6.0) -> None:
        self.threshold = threshold

    def evaluate(self, subject: str, candidate: Candidate, context: dict[str, Any]) -> GateReport:
        return self._report(subject, float(candidate.meta.get("lse_c", 0.0)), context.get("attempt", 1))


# --------------------------------------------------------------------------
# the retry ladder
# --------------------------------------------------------------------------

class RetryPolicy(BaseModel):
    """How to respond to a failed gate, in escalating order."""
    model_config = ConfigDict(extra="forbid")

    max_attempts: int = 3
    adapter_step: float = Field(default=0.12, ge=0.0)
    adapter_ceiling: float = Field(default=1.1, ge=0.0)
    motion_decay: float = Field(default=0.6, gt=0.0, le=1.0)

    def mutate(self, params: GenParams, failed: list[GateReport], attempt: int) -> GenParams:
        """Turn a different knob each time rather than re-rolling the same one."""
        nxt = params.model_copy(deep=True)
        nxt.seed = params.seed + 7919 * attempt      # a stride, not a neighbour

        gates = {report.gate for report in failed}
        if "identity" in gates:
            nxt.adapter_weight = min(self.adapter_ceiling, params.adapter_weight + self.adapter_step)
        if gates & {"identity", "artifacts"}:
            # Identity drift scales with motion, so back the motion off too.
            nxt.motion = round(params.motion * self.motion_decay, 4)
        return nxt

    def suggestion_for(self, failed: list[GateReport]) -> str:
        """What to tell the human when the ladder runs out."""
        if not failed:
            return "no failing gate recorded"
        actions = [report.action for report in failed if report.action]
        return actions[0] if actions else "review manually"


class AttemptOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str
    stage: str
    chosen: Candidate | None = None
    reports: list[GateReport] = []
    attempts: int = 0
    escalation: Escalation | None = None

    @property
    def passed(self) -> bool:
        return self.chosen is not None and self.escalation is None


def run_gated(
    *,
    subject: str,
    stage: str,
    generate: Callable[[GenParams], list[Candidate]],
    gates: Sequence[Gate],
    params: GenParams,
    policy: RetryPolicy | None = None,
    context: dict[str, Any] | None = None,
) -> AttemptOutcome:
    """Generate, score, and either commit or escalate.

    `generate` may return several candidates; the best-scoring passing one wins.
    Generating a handful and picking is cheaper than one careful attempt, which
    is why the image stage asks for eight.
    """
    policy = policy or RetryPolicy()
    base_context = dict(context or {})
    all_reports: list[GateReport] = []
    best_failing: tuple[float, Candidate] | None = None
    last_failed: list[GateReport] = []

    for attempt in range(1, policy.max_attempts + 1):
        candidates = generate(params)
        if not candidates:
            raise RuntimeError(f"{stage} produced no candidates for {subject}")

        scored: list[tuple[float, Candidate, list[GateReport]]] = []
        for candidate in candidates:
            reports = [
                gate.evaluate(subject, candidate, {**base_context, "attempt": attempt})
                for gate in gates
            ]
            scored.append((_score(reports), candidate, reports))

        scored.sort(key=lambda row: row[0], reverse=True)
        winning_score, winner, winning_reports = scored[0]
        # Only the winner's reports are kept: the other seven are noise.
        all_reports.extend(winning_reports)

        if all(report.passed for report in winning_reports):
            return AttemptOutcome(
                subject=subject, stage=stage, chosen=winner,
                reports=all_reports, attempts=attempt,
            )

        if best_failing is None or winning_score > best_failing[0]:
            best_failing = (winning_score, winner)
        last_failed = [report for report in winning_reports if not report.passed]
        params = policy.mutate(params, last_failed, attempt)

    return AttemptOutcome(
        subject=subject, stage=stage,
        chosen=best_failing[1] if best_failing else None,
        reports=all_reports, attempts=policy.max_attempts,
        escalation=Escalation(
            subject=subject, stage=stage, attempts=policy.max_attempts,
            last_report=last_failed[0] if last_failed else None,
            suggestion=policy.suggestion_for(last_failed),
        ),
    )


def _score(reports: list[GateReport]) -> float:
    """Rank candidates by how comfortably they clear their gates.

    A candidate that fails anything is ranked below every candidate that passes
    everything, so 'best of eight' can never prefer a pretty reject.
    """
    if not reports:
        return 0.0
    failures = sum(not report.passed for report in reports)
    margin = sum(
        report.margin if report.gate != "artifacts" else -report.value
        for report in reports
    ) / len(reports)
    return -1000.0 * failures + margin
