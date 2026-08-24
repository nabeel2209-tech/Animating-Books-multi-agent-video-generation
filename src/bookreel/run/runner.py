"""The Showrunner: drives the graph, holds it at human gates, and reports.

It is not an agent. It routes, enforces the retry cap, keeps the budget ledger,
and stops the run where a person has to look.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import Command
from pydantic import BaseModel, ConfigDict

from .graph import build_graph, sqlite_checkpointer
from .state import Budget, RunState, Tier, new_state, spend_summary
from .studio import Studio


class PendingGate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gate: str
    summary: dict[str, Any] = {}


class RunResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    finished: bool
    tier: str
    awaiting: PendingGate | None = None
    halted: str | None = None
    final_cut: str | None = None
    notices: list[str] = []
    spend: dict[str, float] = {}
    counts: dict[str, int] = {}
    escalations: int = 0
    failed_gates: int = 0


class Showrunner:
    def __init__(self, studio: Studio, *, thread_id: str = "main") -> None:
        self.studio = studio
        self.thread_id = thread_id
        self.checkpointer = sqlite_checkpointer(studio.checkpoint_path)
        self.graph = build_graph(studio, checkpointer=self.checkpointer)

    @property
    def config(self) -> dict:
        return {"configurable": {"thread_id": self.thread_id}, "recursion_limit": 100}

    # -- driving -----------------------------------------------------------

    def start(self, tier: Tier = Tier.STORYBOARD, *, budget: Budget | None = None) -> RunResult:
        state = new_state(
            run_dir=str(self.studio.run_dir),
            bible_path=str(self.studio.bible.root),
            cache_path=str(self.studio.cache.root),
            tier=tier, budget=budget,
        )
        return self._drive(state)

    def approve(self, *, note: str = "") -> RunResult:
        return self._drive(Command(resume={"approved": True, "note": note}))

    def reject(self, *, note: str = "") -> RunResult:
        return self._drive(Command(resume={"approved": False, "note": note}))

    def resume(self) -> RunResult:
        """Continue an interrupted or crashed run from its last checkpoint."""
        return self._drive(None)

    def _drive(self, payload: Any) -> RunResult:
        result = self.graph.invoke(payload, config=self.config)
        return self._summarise(result)

    # -- reporting ---------------------------------------------------------

    def snapshot(self) -> RunState:
        return self.graph.get_state(self.config).values

    def _summarise(self, result: dict) -> RunResult:
        interrupts = result.get("__interrupt__") or []
        awaiting = None
        if interrupts:
            payload = getattr(interrupts[0], "value", interrupts[0])
            awaiting = PendingGate(
                gate=payload.get("gate", "?"), summary=payload.get("summary", {})
            )

        produced = result.get("produced", [])
        counts: dict[str, int] = {}
        for item in produced:
            counts[item.stage] = counts.get(item.stage, 0) + 1

        reports = result.get("reports", [])
        return RunResult(
            finished=not awaiting and not result.get("halted"),
            tier=result.get("tier", Tier.STORYBOARD.value),
            awaiting=awaiting,
            halted=result.get("halted"),
            final_cut=result.get("final_cut"),
            notices=list(result.get("notices", [])),
            spend=spend_summary(list(result.get("charges", []))),
            counts=counts,
            escalations=len(result.get("escalations", [])),
            failed_gates=sum(1 for report in reports if not report.passed),
        )
