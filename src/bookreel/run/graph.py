"""The graph.

Phases run in order. Inside the render phase the work fans out across scenes and
rejoins at a barrier -- parallel across scenes, sequential within one, because
the continuity chain is only meaningful in shot order.

The ladder is enforced by routing, not by convention: a run that asked for a
storyboard cannot fall through into paying for video.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .nodes import make_nodes
from .state import (
    Approval, Budget, Charge, Escalation, GateReport, Produced, RunState, Tier,
)
from .studio import Studio

# Our own types that travel through checkpoints. Declaring them explicitly
# keeps deserialisation on an allowlist instead of accepting anything the
# checkpoint file happens to name.
CHECKPOINT_TYPES = (Approval, Budget, Charge, Escalation, GateReport, Produced)


def build_graph(studio: Studio, *, checkpointer: Any | None = None):
    nodes = make_nodes(studio)
    graph = StateGraph(RunState)

    for name, fn in nodes.items():
        graph.add_node(name, fn)
    graph.add_node("collect", _collect)

    graph.add_edge(START, "ingest")
    graph.add_edge("ingest", "plan")
    graph.add_edge("plan", "refine")
    graph.add_edge("refine", "cast")
    graph.add_edge("cast", "cast_visual")
    graph.add_edge("cast_visual", "gate_story")

    graph.add_conditional_edges("gate_story", _after_story, ["speech", END])
    graph.add_conditional_edges("speech", _fan_out_batches, ["render_batch", "collect"])
    graph.add_edge("render_batch", "collect")
    graph.add_conditional_edges("collect", _after_render, ["gate_pacing", END])
    graph.add_conditional_edges("gate_pacing", _after_pacing, ["sync", END])
    graph.add_edge("sync", "assemble")
    graph.add_edge("assemble", END)

    return graph.compile(checkpointer=checkpointer)


def sqlite_checkpointer(path: Path | str) -> SqliteSaver:
    """Persistent checkpoints, so a crash at hour three costs hours one and two nothing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), check_same_thread=False)
    serde = JsonPlusSerializer(allowed_msgpack_modules=None).with_msgpack_allowlist(
        list(CHECKPOINT_TYPES)
    )
    return SqliteSaver(connection, serde=serde)


# --------------------------------------------------------------------------
# routing
# --------------------------------------------------------------------------

def _collect(state: RunState) -> dict:
    """Barrier after the scene fan-out; also where the budget can halt a run."""
    budget: Budget = state.get("budget") or Budget()
    breach = budget.exceeded_by(list(state.get("charges", [])))
    produced = state.get("produced", [])
    keyframes = sum(1 for item in produced if item.stage == "keyframe")
    clips = sum(1 for item in produced if item.stage == "clip")

    update: dict = {"notices": [f"rendered {keyframes} keyframes, {clips} clips"]}
    if breach:
        update["halted"] = f"budget: {breach}"
    return update


def _after_story(state: RunState) -> str:
    return END if state.get("halted") else "speech"


def _fan_out_batches(state: RunState) -> list[Send] | str:
    """One branch per backend configuration, not one per scene.

    Per-scene fan-out fed the renderer a round-robin of frames that alternately
    did and did not need the identity adapter, and each switch reloaded 2.4 GB
    of models. Grouping by configuration turns 25 switches into one.
    """
    if not (state.get("scene_ids") or []):
        return "collect"
    tier = state.get("tier", Tier.STORYBOARD.value)
    budget = state.get("budget") or Budget()
    return [
        Send("render_batch", {"group": group, "tier": tier, "budget": budget})
        for group in ("conditioned", "plain")
    ]


def _after_render(state: RunState) -> str:
    """Each tier ends once its own deliverable exists.

    The pacing gate guards the expensive step, so it only fires on a run that
    is actually going to pay for it. An animatic run *is* the pacing review.
    """
    if state.get("halted"):
        return END
    tier = Tier(state.get("tier", Tier.STORYBOARD.value))
    return "gate_pacing" if tier is Tier.FINAL else END


def _after_pacing(state: RunState) -> str:
    return END if state.get("halted") else "sync"
