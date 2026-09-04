"""Graph nodes.

Each node owns one stage, reads what it needs from the bible, and returns only
append-only facts. Anything expensive goes through the cache, so a resumed run
re-enters a node and finds its completed work already there.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.types import interrupt

from ..agents import (
    CastingAgent, CoverageAgent, Director, Librarian, LoreKeeper, Screenwriter,
    SoundDesigner, load_embedding,
)
from ..editor import Editor, FFmpegError, ffmpeg_available
from ..bible.models import Character, Line, Location, Scene, Shot
from ..providers.base import IdentityRef, ImageRequest, SpeechRequest, VideoRequest
from ..hashing import content_hash
from ..timing import duration_for_frames, emphasis_for, frames_for
from .gates import (
    ArtifactGate, Candidate, DurationGate, GenParams, IdentityGate, SyncGate, run_gated,
)
from .state import Approval, Budget, Charge, Produced, RunState, Tier
from .studio import Studio

# A small bank so every character gets a distinct, stable timbre.
VOICE_BANK = ["vctk_p225", "vctk_p226", "vctk_p227", "vctk_p228", "vctk_p229", "vctk_p230"]
# Deliberately not from the cast bank: the narrator is not a character in the
# room, and sharing a timbre with one makes the film sound like they are.
NARRATOR_VOICE = "narrator"


def make_nodes(studio: Studio) -> dict[str, Any]:
    """Bind every node to one Studio and return them by name."""

    # -- 01 understand -----------------------------------------------------

    def ingest(state: RunState) -> dict:
        scenes = Librarian().ingest(studio.bible)
        return {
            "scene_ids": [scene.id for scene in scenes],
            "charges": [Charge(node="ingest", unit="wall_seconds", amount=0.0)],
            "notices": [
                f"images: {studio.image_status}",
                f"faces:  {studio.face_status}",
                f"speech: {studio.speech_status}",
                f"segmented into {len(scenes)} scenes",
            ],
        }

    # -- 02 plan -----------------------------------------------------------

    def plan(state: RunState) -> dict:
        totals = CoverageAgent().run(studio.bible)
        return {
            "notices": [
                f"baseline coverage: {totals['characters']} characters, "
                f"{totals['lines']} lines, {totals['shots']} shots"
            ],
            "charges": [Charge(node="plan", unit="wall_seconds", amount=0.0)],
        }

    def refine(state: RunState) -> dict:
        """Let a local model improve what the baseline laid down.

        Nothing here creates records. Each pass edits existing ones, so a run
        without a model produces the same film, just a blunter one.
        """
        if studio.llm is None:
            return {"notices": [f"refinement skipped -- {studio.llm_status}"]}

        notices = [f"local model: {studio.llm_status}"]
        charges: list[Charge] = []
        for agent_class in (LoreKeeper, Screenwriter, Director):
            agent = agent_class(llm=studio.llm, cache=studio.cache)
            result = agent.run(studio.bible)
            if "skipped" in result:
                notices.append(f"{agent.name}: {result['skipped']}")
                continue
            detail = ", ".join(
                f"{key}={len(value) if isinstance(value, list) else value}"
                for key, value in result.items() if key != "calls"
            )
            notices.append(f"{agent.name}: {detail} ({result.get('calls', 0)} calls)")
            for failure in agent.failures[:3]:
                notices.append(f"  {agent.name} fell back to baseline -- {failure}")
            charges.append(Charge(
                node="refine", subject=agent.name, unit="requests",
                amount=float(result.get("calls", 0)),
            ))
        return {"notices": notices, "charges": charges}

    def cast(state: RunState) -> dict:
        """Fix a voice per character for the whole film.

        Visual locks are not trained yet, so identity is verified against the
        backend's reference embedding. That keeps the gate honest about what it
        is measuring rather than skipping it.
        """
        notices = []
        for index, character in enumerate(studio.bible.all(Character)):
            if character.voice.is_cast:
                continue
            character.voice.voice_id = VOICE_BANK[index % len(VOICE_BANK)]
            studio.bible.put(character, by="voice-caster", reason="assigned voice from bank")
            notices.append(f"{character.name} -> {character.voice.voice_id}")
        return {"notices": [f"cast: {', '.join(notices)}"] if notices else []}

    def cast_visual(state: RunState) -> dict:
        """Lock one face per character before a single shot is rendered."""
        if not studio.casting:
            return {"notices": [
                "visual casting skipped -- no identity conditioning available, "
                "so a sheet could not agree with itself"
            ]}
        agent = CastingAgent(
            studio.backends.image, studio.backends.face, studio.cache,
            candidates=max(4, studio.candidates),
        )
        result = agent.run(studio.bible)
        notices = [
            f"visual casting: {len(result['cast'])} locked, {result['images']} reference images"
        ]
        notices.extend(f"  not locked -- {reason}" for reason in result["rejected"][:3])
        return {
            "notices": notices,
            "charges": [Charge(node="cast_visual", unit="requests",
                               amount=float(result["images"]))],
        }

    # -- human gates -------------------------------------------------------

    def _gate(state: RunState, name: str, summary: dict) -> dict:
        if state.get("approvals", {}).get(name):
            return {}
        if studio.auto_approve:
            return {"approvals": {name: Approval(gate=name, approved=True, by="auto")}}
        decision = interrupt({"gate": name, "summary": summary})
        approved = bool(decision if isinstance(decision, bool) else decision.get("approved", False))
        note = "" if isinstance(decision, bool) else str(decision.get("note", ""))
        if not approved:
            return {
                "approvals": {name: Approval(gate=name, approved=False, note=note)},
                "halted": f"{name} gate rejected: {note or 'no reason given'}",
            }
        return {"approvals": {name: Approval(gate=name, approved=True, note=note)}}

    def gate_story(state: RunState) -> dict:
        bible = studio.bible
        return _gate(state, "story", {
            "scenes": bible.count(Scene),
            "characters": [c.name for c in bible.all(Character)],
            "cast": [c.name for c in bible.all(Character) if c.visual.is_locked],
            "shots": bible.count(Shot),
            "review": "character sheets and the shot list, before anything is rendered",
        })

    def gate_pacing(state: RunState) -> dict:
        clips = [item for item in state.get("produced", []) if item.stage == "clip"]
        runtime = sum(float(item.meta.get("duration_s", 0.0)) for item in clips)
        return _gate(state, "pacing", {
            "clips": len(clips),
            "runtime_s": round(runtime, 1),
            "review": "pacing and the shot list, before paying for final render",
        })

    # -- 03 render: speech first -------------------------------------------

    def speech(state: RunState) -> dict:
        """Render every line, then write the measured duration onto its shot.

        This is the whole reason sync is a schedule rather than a repair: after
        this node, every shot that carries dialogue knows exactly how long it
        must run.
        """
        bible, cache = studio.bible, studio.cache
        tts, aligner = studio.backends.speech, studio.backends.aligner
        produced: list[Produced] = []
        charges: list[Charge] = []

        voices = {c.id: (c.voice.voice_id or NARRATOR_VOICE) for c in bible.all(Character)}

        for line in bible.all(Line):
            voice_id = voices.get(line.speaker_id or "", NARRATOR_VOICE)
            request = SpeechRequest(
                text=line.text, voice_id=voice_id,
                emotion=line.emotion.value, intensity=line.intensity,
            )
            deps = bible.deps(line=line)
            entry = cache.produce(
                kind="speech", deps=deps,
                params={"voice_id": voice_id, "backend": getattr(tts, "name", "tts")},
                ext=".wav",
                build=lambda path, req=request: {
                    "duration_s": tts.speak(req, path).duration_s
                },
            )
            duration = float(entry.meta["duration_s"])
            line.audio_path = entry.path
            line.duration_s = duration
            line.word_timings = aligner.align(Path(entry.path), line.text)
            bible.put(line, by="voice-actor", reason="rendered and aligned")

            produced.append(Produced(
                subject=line.id, stage="speech", path=entry.path,
                cache_key=entry.key, cached=entry.key in cache, meta={"duration_s": duration},
            ))
            charges.append(Charge(node="speech", subject=line.id, unit="requests", amount=1.0))

        _apply_durations(bible)
        total = sum(float(item.meta["duration_s"]) for item in produced)
        return {
            "produced": produced, "charges": charges,
            "notices": [f"speech: {len(produced)} lines, {total:.1f}s of audio"],
        }

    def _apply_durations(bible) -> None:
        """A shot runs as long as the audio it carries, plus a breath.

        Rounded up to a whole frame, because everything downstream assumes the
        nominal length is the real one. Without this the encoder rounds each
        shot on its own and the drift accumulates -- by the end of a feature the
        subtitles would be seconds out.
        """
        fps = bible.meta.style.fps
        lines = {line.id: line for line in bible.all(Line)}
        for shot in bible.all(Shot):
            carried = [lines[lid].duration_s for lid in shot.line_ids if lid in lines]
            measured = sum(value for value in carried if value)
            # A shot with no line still needs a length; an establisher holds.
            wanted = (measured + 0.35) if measured else 2.0
            shot.duration_s = duration_for_frames(frames_for(wanted, fps), fps)
            bible.put(shot, by="director", reason="duration set from measured audio")

    # -- 03 render: fan out per scene --------------------------------------

    def _needs_identity(shot: Shot, character: Character | None) -> bool:
        """Whether this shot is conditioned on a face."""
        return bool(
            character
            and character.visual.reference_image
            and shot.size.face_fraction >= PLACE_LED_BELOW
        )

    def render_batch(payload: dict) -> dict:  # noqa: C901
        """Render every shot sharing one backend configuration.

        Shots used to fan out per scene, seven branches at a time, which fed
        ComfyUI a round-robin of frames that alternately did and did not need
        the identity adapter. Each switch evicts and reloads CLIP-ViT-H and the
        adapter -- 2.4 GB -- and a 67-shot film made 25 of them. Two branches,
        each internally ordered, make one.

        Within a batch shots keep scene and shot order, so a chain still
        resolves before the shot that needs it.
        """
        group = payload["group"]
        tier = Tier(payload.get("tier", Tier.STORYBOARD.value))
        budget = payload.get("budget") or Budget()
        bible, cache = studio.bible, studio.cache
        style = bible.meta.style
        image, video, face = studio.backends.image, studio.backends.video, studio.backends.face

        produced: list[Produced] = []
        reports: list[Any] = []
        charges: list[Charge] = []
        escalations: list[Any] = []
        def wanted(shot: Shot) -> bool:
            subject = shot.subject_ids[0] if shot.subject_ids else None
            person = bible.find(Character, subject) if subject else None
            return _needs_identity(shot, person) == (group == "conditioned")

        batch = sorted(
            (s for s in bible.all(Shot) if wanted(s)),
            key=lambda s: (s.scene_id, s.index),
        )
        rendered: dict[str, Shot] = {s.id: s for s in bible.all(Shot)}

        for shot in batch:
            breach = studio.ledger.breach(budget)
            if breach:
                return {
                    "produced": produced, "reports": reports, "charges": charges,
                    "escalations": escalations,
                    "notices": [f"{group}: stopped mid-batch, {breach}"],
                }
            subject_id = shot.subject_ids[0] if shot.subject_ids else None
            character = bible.find(Character, subject_id) if subject_id else None
            prompt = _shot_prompt(bible, shot, character)

            reference = None
            if character and character.visual.face_embedding:
                try:
                    reference = load_embedding(character.visual.face_embedding)
                except (OSError, ValueError, KeyError):
                    reference = None

            # A face covering three percent of the frame has no identity to
            # be consistent with, and conditioning on a face crop drags the
            # reference's framing and its plain backdrop into the shot -- which
            # is what turned establishing wides into portraits.
            place_led = not _needs_identity(shot, character)
            if place_led:
                reference = None

            identities = []
            if character:
                identities.append(IdentityRef(
                    character_id=character.id,
                    lora_path=character.visual.lora_path,
                    lora_weight=character.visual.lora_weight,
                    face_embedding=character.visual.face_embedding,
                    reference_image=None if place_led else character.visual.reference_image,
                    appearance=character.canon.to_prompt(),
                ))

            # Chain from the previous frame only when it shows the same person
            # *and* was framed alike. A different person survives the low
            # denoise and renders as the wrong character; a different framing
            # drags a wide composition into a close-up, and every chain that
            # crossed that boundary in the last film went wide-to-close or
            # close-to-wide.
            chain_from = None
            if shot.continuity:
                earlier = rendered.get(shot.continuity.from_shot_id)
                if earlier and earlier.keyframe_path:
                    earlier_subject = earlier.subject_ids[0] if earlier.subject_ids else None
                    same_person = earlier_subject == subject_id
                    same_framing = (
                        (earlier.size.face_fraction >= PLACE_LED_BELOW)
                        == (shot.size.face_fraction >= PLACE_LED_BELOW)
                    )
                    if same_person and same_framing:
                        chain_from = earlier.keyframe_path

            def build_candidates(params: GenParams, _shot=shot, _ids=identities,
                                 _prompt=prompt, _prev=chain_from) -> list[Candidate]:
                found = []
                # Rebuilt per attempt: the retry ladder raises the adapter
                # weight when identity fails, and that has to reach the request.
                # Binding the identities once meant the ladder's second rung
                # only ever changed the cache key -- it looked like escalation
                # and was a re-roll of the same settings.
                strengthened = [
                    ref.model_copy(update={"adapter_weight": params.adapter_weight})
                    for ref in _ids
                ]
                for offset in range(params.candidates):
                    seed = params.seed + offset
                    request = ImageRequest(
                        prompt=_prompt, style=style, identities=strengthened,
                        depth_source=_shot.location_id,
                        init_image=_prev,
                        init_denoise=_shot.continuity.denoise if _shot.continuity else 0.35,
                        seed=seed,
                    )
                    entry = cache.produce(
                        kind="keyframe",
                        deps=bible.deps(shot=_shot, character=character, style=style),
                        # The prompt itself belongs in the key. It is composed
                        # in code from several records, so keying on those
                        # records alone means a change to how prompts are built
                        # -- adding the location, say -- silently reuses every
                        # frame rendered under the old wording.
                        params={"seed": seed, "adapter": params.adapter_weight,
                                "chained": bool(_prev), "prompt": _prompt,
                                "conditioned": bool(_ids and _ids[0].reference_image)},
                        ext=".png",
                        build=lambda path, req=request: image.generate(req, path).meta,
                    )
                    found.append(Candidate(path=entry.path, seed=seed, meta=dict(entry.meta)))
                return found

            outcome = run_gated(
                subject=shot.id, stage="keyframe", generate=build_candidates,
                gates=[IdentityGate(face, character.visual.identity_floor if character else 0.55),
                       ArtifactGate()],
                params=GenParams(
                    seed=stable_seed(shot.id),
                    adapter_weight=identities[0].adapter_weight if identities else 0.8,
                    candidates=studio.candidates,
                ),
                policy=studio.policy,
                context={"character_id": subject_id, "reference": reference},
            )
            reports.extend(outcome.reports)
            keyframe_charge = Charge(
                node="keyframe", subject=shot.id, unit="requests",
                amount=float(outcome.attempts * studio.candidates),
            )
            charges.append(keyframe_charge)
            studio.ledger.add(keyframe_charge)
            if outcome.escalation:
                escalations.append(outcome.escalation)
            if not outcome.chosen:
                continue

            shot.keyframe_path = outcome.chosen.path
            rendered[shot.id] = shot
            produced.append(Produced(
                subject=shot.id, stage="keyframe", path=outcome.chosen.path,
                cache_key="", meta={"attempts": outcome.attempts},
            ))

            if not tier.includes(Tier.ANIMATIC):
                bible.put(shot, by="cinematographer", reason="keyframe committed")
                continue

            duration = shot.duration_s or 2.0
            clip_request = VideoRequest(
                first_frame=outcome.chosen.path, prompt=shot.action,
                duration_s=duration, fps=style.fps, motion=shot.move.motion_budget,
                seed=outcome.chosen.seed,
            )
            clip = cache.produce(
                kind="clip", deps=bible.deps(shot=shot, style=style),
                params={"frame": Path(outcome.chosen.path).name, "duration_s": duration},
                ext=".gif",
                build=lambda path, req=clip_request: video.animate(req, path).model_dump(),
            )
            clip_outcome = run_gated(
                subject=shot.id, stage="clip",
                generate=lambda params, e=clip: [Candidate(path=e.path, meta=dict(e.meta))],
                gates=[DurationGate()], params=GenParams(candidates=1),
                policy=studio.policy, context={"expected_duration_s": duration},
            )
            reports.extend(clip_outcome.reports)
            clip_charge = Charge(
                node="clip", subject=shot.id, unit="gpu_seconds",
                amount=round(duration * 1.5, 2),
            )
            charges.append(clip_charge)
            studio.ledger.add(clip_charge)
            if clip_outcome.escalation:
                escalations.append(clip_outcome.escalation)
            else:
                shot.clip_path = clip.path
                produced.append(Produced(
                    subject=shot.id, stage="clip", path=clip.path,
                    cache_key=clip.key, meta={"duration_s": duration},
                ))
            bible.put(shot, by="cinematographer", reason="keyframe and clip committed")

        return {
            "produced": produced, "reports": reports,
            "charges": charges, "escalations": escalations,
        }

    # -- 04 finish ---------------------------------------------------------

    def sync(state: RunState) -> dict:
        """Lip-sync only where the framing can carry it."""
        bible = studio.bible
        lipsync = studio.backends.lipsync
        lines = {line.id: line for line in bible.all(Line)}
        reports, charges, produced, notices = [], [], [], []
        attempted = skipped = 0

        for shot in bible.all(Shot):
            if not shot.clip_path:
                continue
            if not shot.needs_lip_sync():
                skipped += 1
                continue
            spoken = next((lines[lid] for lid in shot.line_ids if lid in lines), None)
            if not spoken or not spoken.audio_path:
                continue

            attempted += 1
            clip_path, audio_path = Path(shot.clip_path), Path(spoken.audio_path)
            score = lipsync.score(clip_path, audio_path)
            outcome = run_gated(
                subject=shot.id, stage="lipsync",
                generate=lambda params, c=clip_path, s=score: [
                    Candidate(path=str(c), meta={"lse_c": s})
                ],
                gates=[SyncGate()], params=GenParams(candidates=1), policy=studio.policy,
            )
            reports.extend(outcome.reports)
            charges.append(Charge(node="lipsync", subject=shot.id, unit="gpu_seconds", amount=4.0))
            if outcome.escalation:
                # Reframing is the Director's call, so record it rather than
                # shipping a mouth that does not match the words.
                notices.append(f"{shot.id}: sync below floor, marked for reframe")
                continue
            out = studio.run_dir / "synced" / f"{shot.id}.gif"
            result = lipsync.apply(clip_path, audio_path, out)
            produced.append(Produced(subject=shot.id, stage="lipsync", path=result.path,
                                     cache_key="", meta={"lse_c": score}))

        notices.append(f"lip-sync: {attempted} attempted, {skipped} framed to avoid it")
        return {"reports": reports, "charges": charges, "produced": produced, "notices": notices}

    def assemble(state: RunState) -> dict:
        """Write the edit decision list, then cut the film from it.

        The list is written either way: it is the readable record of what the
        Director decided, and it is what a human diffs when a cut looks wrong.
        """
        bible = studio.bible
        shots = [shot for shot in bible.all(Shot) if shot.clip_path]
        edl_path = studio.run_dir / "edit.edl"
        edl_path.parent.mkdir(parents=True, exist_ok=True)

        lines = {line.id: line for line in bible.all(Line)}
        rows, clock = [], 0.0
        for shot in shots:
            duration = shot.duration_s or 2.0
            audio = next((lines[lid].audio_path for lid in shot.line_ids if lid in lines), "")
            rows.append(
                f"{clock:9.3f}  {duration:7.3f}  {shot.transition_in.value:9}  "
                f"{shot.clip_path}  {audio or '-'}"
            )
            clock += duration
        edl_path.write_text(
            "# start      dur     transition  clip  audio\n" + "\n".join(rows) + "\n",
            encoding="utf-8",
        )
        notices = [f"edit list: {len(shots)} shots, {clock:.1f}s runtime"]

        available, detail = ffmpeg_available()
        if not available:
            notices.append(f"not cut -- {detail}")
            return {"final_cut": str(edl_path), "notices": notices,
                    "charges": [Charge(node="assemble", unit="wall_seconds", amount=0.0)]}

        # Ambience and a drone under the whole film. A story told over silence
        # reads as a slideshow however good the pictures are.
        bed = None
        try:
            per_scene: dict[str, float] = {}
            for shot in shots:
                per_scene[shot.scene_id] = per_scene.get(shot.scene_id, 0.0) + (shot.duration_s or 0.0)
            designer = SoundDesigner(studio.cache)
            built = designer.build_bed(bible, per_scene, studio.run_dir / "work" / "bed.wav")
            bed = Path(built["path"])
            notices.append(f"sound: bed across {built['scenes']} scenes, {built['seconds']:.0f}s")
        except Exception as exc:  # noqa: BLE001 -- a silent film still ships
            notices.append(f"sound: no bed ({type(exc).__name__}: {str(exc)[:80]})")

        try:
            report = Editor(bible, studio.cache, studio.run_dir).render(bed=bed)
        except FFmpegError as exc:
            notices.append(f"cut failed, edit list kept: {exc}")
            return {"final_cut": str(edl_path), "notices": notices,
                    "charges": [Charge(node="assemble", unit="wall_seconds", amount=0.0)]}

        notices.append(
            f"cut: {report.shots} shots in {report.segments} segments "
            f"({report.dissolves} dissolves), {report.duration_s:.1f}s"
            + (", scored" if report.scored else ", unscored")
        )
        notices.extend(report.warnings[:3])
        return {
            "final_cut": report.path,
            "notices": notices,
            "charges": [Charge(node="assemble", unit="wall_seconds", amount=0.0)],
        }

    return {
        "ingest": ingest, "plan": plan, "refine": refine, "cast": cast,
        "cast_visual": cast_visual,
        "gate_story": gate_story, "gate_pacing": gate_pacing,
        "speech": speech, "render_batch": render_batch,
        "sync": sync, "assemble": assemble,
    }


def stable_seed(key: str) -> int:
    """A seed that survives a restart.

    `hash()` is salted per process, so using it here gave every shot a fresh
    seed on every run. Nothing matched the cache, everything re-rendered, and
    resuming a long run silently cost as much as starting it over -- the exact
    failure the checkpointing is meant to prevent.
    """
    return int(content_hash(key, strip_volatile=False)[:8], 16) % 100000


# Below this share of frame, a shot is about a place rather than a person, so
# the location leads the prompt and the subject is described briefly.
PLACE_LED_BELOW = 0.12


def _shot_prompt(bible, shot: Shot, character: Character | None) -> str:
    """Compose the shot prompt. Style is never written here -- it is locked.

    Order matters: a diffusion model weights the front of a prompt most, so a
    wide shot leads with its location and a close shot leads with its subject.
    Before this, no prompt mentioned the location at all -- the Lore Keeper's
    five named settings sat unused in the bible while every establishing wide
    rendered as a portrait on a plain wall.
    """
    frame = [f"{shot.size.value.upper()}, {shot.angle.value} angle"]

    place = None
    if shot.location_id:
        location = bible.find(Location, shot.location_id)
        if location:
            place = location.name
            if location.description:
                place = f"{place} -- {location.description}"

    scene = bible.find(Scene, shot.scene_id)
    when = ", ".join(
        part for part in ((scene.time_of_day if scene else None),
                          (scene.mood if scene else None)) if part
    )

    subject = None
    if character:
        appearance = character.canon.to_prompt()
        place_led = shot.size.face_fraction < PLACE_LED_BELOW
        if place_led:
            # A figure in a landscape, not a portrait with scenery behind it.
            subject = f"{character.name}, a small figure in the frame"
        else:
            subject = character.name + (f" ({appearance})" if appearance else "")

    ordered = (
        [place, when, subject] if (place and shot.size.face_fraction < PLACE_LED_BELOW)
        else [subject, place, when]
    )
    parts = frame + [p for p in ordered if p]
    if shot.composition:
        parts.append(shot.composition)
    if shot.action:
        parts.append(shot.action)
    return ". ".join(parts)
