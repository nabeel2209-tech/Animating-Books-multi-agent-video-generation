"""Visual casting: deciding what each character actually looks like, once.

This is the answer to character drift. A description in a prompt samples a fresh
person every time -- the same words give you siblings, not the same woman. So
casting runs once per character and produces two artifacts that every later
generation is conditioned on and judged against:

* a turnaround sheet, a small set of images of one face across angles and
  expressions under flat light;
* the mean face embedding over that sheet, which is the reference every keyframe
  is scored against.

Choosing the face needs no human and no second model. Generate a handful of
candidates from the character card and keep the *medoid* -- the one most similar
to all the others. That is the face this prompt most typically produces, which
makes it the one the model will be most able to reproduce later.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ..bible.models import Character, StyleLock
from ..bible.store import Bible
from ..cache import AssetCache
from ..providers.base import IdentityRef, ImageRequest

# Angles and expressions a later shot might need. Flat light and a plain
# background on purpose: the sheet is a reference, not a picture.
TURNAROUND_VIEWS: tuple[tuple[str, str], ...] = (
    ("front", "facing camera, neutral expression"),
    ("three_quarter", "three-quarter view, neutral expression"),
    ("profile", "profile view, neutral expression"),
    ("front_speaking", "facing camera, mid-speech, mouth open"),
    ("front_grieving", "facing camera, grieving, eyes lowered"),
    ("three_quarter_wry", "three-quarter view, faint wry smile"),
)
SHEET_STYLE = (
    "reference portrait, flat even lighting, plain mid-grey background, "
    "sharp focus, head and shoulders"
)


@dataclass
class CastingResult:
    character_id: str
    portrait: str | None = None
    sheet: list[str] = field(default_factory=list)
    embedding_path: str | None = None
    cohesion: float = 0.0
    passed: bool = False
    note: str = ""


class CastingAgent:
    """Locks one face per character before a single shot is rendered."""

    name = "casting-visual"

    # A sheet needs enough views to average over; below this it stops being a
    # reference and becomes one photograph.
    MIN_SHEET = 4

    def __init__(
        self,
        image: Any,
        face: Any,
        cache: AssetCache,
        *,
        candidates: int = 6,
        cohesion_floor: float = 0.45,
        attempts: int = 2,
        views: Sequence[tuple[str, str]] = TURNAROUND_VIEWS,
    ) -> None:
        self.image = image
        self.face = face
        self.cache = cache
        self.candidates = candidates
        # How alike the sheet's own faces must be. A sheet that disagrees with
        # itself cannot be a reference for anything.
        # 0.45, not the 0.70 this started at. That figure was calibrated
        # against the placeholder backend, whose "sheet" was six near-identical
        # panels. Real ArcFace over a genuine turnaround scores far lower,
        # because a profile and a front view of one person legitimately differ:
        # on the first real run Elena scraped 0.70 only after outlier views were
        # pruned, and two of three characters failed to lock at all.
        #
        # What the floor has to do is separate one person from two. Measured on
        # this corpus, two different characters score about 0.27, and the same
        # character across shots with the adapter scores 0.86. 0.45 sits clear
        # of the first without demanding the second from a sheet that is
        # deliberately full of different angles.
        self.cohesion_floor = cohesion_floor
        self.attempts = attempts
        self.views = tuple(views)

    # -- the pass ----------------------------------------------------------

    # How far above the best wrong-character score the floor should sit.
    FLOOR_MARGIN = 0.03
    FLOOR_RANGE = (0.30, 0.60)

    def calibrate_floors(self, bible: Bible) -> dict[str, float]:
        """Set each character's identity floor from measured separation.

        A fixed floor is wrong the moment anything changes. It was calibrated
        against the placeholder backend, then against 1024x576 frames, and both
        times it silently became either a rubber stamp or a rejection machine --
        at 1344x768 a floor of 0.45 rejected 46% of first attempts and tripled
        the render cost.

        What the floor actually has to do is separate this person from everyone
        else in the film, and that is measurable: take the highest score any
        *other* character's reference gets against this one, and sit just above
        it. No guessing, and it re-derives itself whenever casting reruns.
        """
        cast = [c for c in bible.all(Character) if c.visual.face_embedding]
        if len(cast) < 2:
            return {}
        refs = {c.id: load_embedding(c.visual.face_embedding) for c in cast}

        # What a rendered picture of each character actually embeds as. The
        # reference is a mean over a sheet, so reference-to-reference sits far
        # lower than frame-to-reference and would set the floor much too low.
        rendered: dict[str, list[list[float]]] = {}
        for c in cast:
            vectors = [self.face.embed(Path(p)) for p in c.visual.sheet_images]
            rendered[c.id] = [v for v in vectors if v]

        floors: dict[str, float] = {}
        low, high = self.FLOOR_RANGE
        for cid, vector in refs.items():
            others = [v for other, vs in rendered.items() if other != cid for v in vs]
            if not others:
                continue
            rival = max(_cosine(vector, other) for other in others)
            floor = min(high, max(low, rival + self.FLOOR_MARGIN))
            character = bible.get(Character, cid)
            if abs(character.visual.identity_floor - floor) > 1e-6:
                character.visual.identity_floor = round(floor, 3)
                bible.put(character, by=self.name,
                          reason=f"identity floor set from measured separation ({floor:.3f})")
            floors[cid] = round(floor, 3)
        return floors

    def run(self, bible: Bible, *, force: bool = False) -> dict[str, Any]:
        results: list[CastingResult] = []
        for character in bible.all(Character):
            if character.visual.is_locked and not force:
                continue
            result = self.cast(bible, character)
            results.append(result)
            if not result.passed:
                continue
            character.visual.reference_sheet = str(Path(result.sheet[0]).parent) if result.sheet else None
            character.visual.reference_image = result.portrait
            character.visual.sheet_images = list(result.sheet)
            character.visual.face_embedding = result.embedding_path
            bible.put(
                character, by=self.name,
                reason=f"identity locked, sheet cohesion {result.cohesion:.2f}",
            )

        floors = self.calibrate_floors(bible)
        return {
            "cast": [r.character_id for r in results if r.passed],
            "rejected": [f"{r.character_id}: {r.note}" for r in results if not r.passed],
            "images": sum(len(r.sheet) for r in results),
            "floors": floors,
        }

    def cast(self, bible: Bible, character: Character) -> CastingResult:
        style = bible.meta.style
        appearance = character.canon.to_prompt()
        if not appearance:
            return CastingResult(
                character.id, note="no appearance on the character card yet"
            )

        last = CastingResult(character.id, note="not attempted")
        for attempt in range(1, self.attempts + 1):
            last = self._attempt(bible, character, style, appearance, attempt)
            if last.passed:
                return last
        return last

    def _attempt(self, bible, character, style, appearance: str, attempt: int) -> CastingResult:
        portraits = self._portraits(bible, character, style, appearance, attempt)
        if not portraits:
            return CastingResult(character.id, note="no portrait could be generated")

        chosen, spread = self._medoid(portraits)
        # Crop before the sheet, not after: the sheet is generated *conditioned
        # on* this crop, which is what makes six views one person rather than
        # six siblings. Casting bootstraps identity out of a single choice.
        conditioning = self._face_crop(bible, character, chosen)
        sheet = self._turnaround(
            bible, character, style, appearance, chosen, attempt, reference=conditioning
        )
        if not sheet:
            return CastingResult(character.id, portrait=chosen, note="turnaround failed")

        kept, dropped, cohesion = self._prune(sheet)
        if cohesion < self.cohesion_floor or len(kept) < self.MIN_SHEET:
            return CastingResult(
                character.id, portrait=chosen, sheet=sheet, cohesion=cohesion,
                note=(f"attempt {attempt}: cohesion {cohesion:.2f} below "
                      f"{self.cohesion_floor:.2f} with {len(kept)} usable views"),
            )

        reference = _mean_vector([self.face.embed(Path(path)) for path in kept])
        path = self._store_embedding(bible, character, reference, cohesion)
        note = f"candidate spread {spread:.2f}"
        if dropped:
            note += f", {len(dropped)} view(s) discarded as off-model"
        return CastingResult(
            character_id=character.id, portrait=conditioning, sheet=kept,
            embedding_path=path, cohesion=cohesion, passed=True, note=note,
        )

    def _face_crop(self, bible, character, portrait: str) -> str:
        """Crop the chosen portrait to the head, for the adapter to condition on.

        An identity adapter given a whole portrait absorbs its backdrop too, so
        a reference shot against plain grey drags that grey into every scene it
        steers. Measured across three shots at adapter weight 0.8, cropping took
        identity from 0.62 to 0.86 while the locations stayed intact.

        Falls back to the full portrait when the face backend cannot crop.
        """
        crop = getattr(self.face, "crop_face", None)
        if crop is None:
            return portrait

        def build(path: Path):
            if not crop(portrait, path):
                # No detectable face: the portrait itself is the best reference.
                Path(path).write_bytes(Path(portrait).read_bytes())
                return {"cropped": False}
            return {"cropped": True}

        entry = self.cache.produce(
            kind="cast.crop",
            deps={"portrait": Path(portrait).name,
                  "character": _appearance_hash(character)},
            params={"margin": 0.7},
            ext=".png",
            build=build,
        )
        return entry.path

    def _prune(self, sheet: list[str]) -> tuple[list[str], list[str], float]:
        """Discard views that disagree with the rest of the sheet.

        One bad take should not disqualify a face. Drop the least typical view
        while doing so still leaves a usable sheet and still improves how much
        the sheet agrees with itself.
        """
        kept = list(sheet)
        dropped: list[str] = []
        vectors = {path: self.face.embed(Path(path)) for path in sheet}
        cohesion = _mean_pairwise([vectors[path] for path in kept])

        while cohesion < self.cohesion_floor and len(kept) > self.MIN_SHEET:
            scores = {
                path: sum(_cosine(vectors[path], vectors[other])
                          for other in kept if other != path) / (len(kept) - 1)
                for path in kept
            }
            worst = min(scores, key=scores.__getitem__)
            candidate = [path for path in kept if path != worst]
            improved = _mean_pairwise([vectors[path] for path in candidate])
            if improved <= cohesion:
                break
            kept, dropped, cohesion = candidate, dropped + [worst], improved
        return kept, dropped, cohesion

    # -- steps -------------------------------------------------------------

    def _portraits(self, bible, character, style: StyleLock, appearance: str, attempt: int = 1) -> list[str]:
        prompt = f"{character.name}. {appearance}. {SHEET_STYLE}"
        paths = []
        for index in range(self.candidates):
            seed = _seed(character.id, f"portrait{attempt}", index)
            entry = self.cache.produce(
                kind="cast.portrait",
                deps={"character": _appearance_hash(character), "style": _style_hash(style)},
                params={"seed": seed, "index": index, "attempt": attempt},
                ext=".png",
                build=lambda path, s=seed: self.image.generate(
                    ImageRequest(
                        prompt=prompt, style=style,
                        identities=[IdentityRef(character_id=character.id, appearance=appearance)],
                        seed=s,
                    ),
                    path,
                ).meta,
            )
            paths.append(entry.path)
        return paths

    def _medoid(self, paths: list[str]) -> tuple[str, float]:
        """Keep the most typical candidate, not the first or a random one.

        The medoid is the face this prompt tends to produce, which is the face
        the model will be most willing to produce again.
        """
        if len(paths) == 1:
            return paths[0], 0.0
        vectors = [self.face.embed(Path(path)) for path in paths]
        scores = [
            sum(_cosine(vector, other) for j, other in enumerate(vectors) if j != i)
            / (len(vectors) - 1)
            for i, vector in enumerate(vectors)
        ]
        best = max(range(len(scores)), key=scores.__getitem__)
        return paths[best], max(scores) - min(scores)

    def _turnaround(
        self, bible, character, style, appearance: str, portrait: str,
        attempt: int = 1, reference: str | None = None,
    ) -> list[str]:
        """Render the sheet with every view conditioned on the chosen face."""
        sheet = []
        for view, description in self.views:
            seed = _seed(character.id, view, attempt)
            entry = self.cache.produce(
                kind="cast.sheet",
                deps={"character": _appearance_hash(character), "style": _style_hash(style),
                      "portrait": Path(portrait).name,
                      "reference": Path(reference).name if reference else ""},
                params={"view": view, "seed": seed, "attempt": attempt},
                ext=".png",
                build=lambda path, d=description, s=seed: self.image.generate(
                    ImageRequest(
                        prompt=f"{character.name}. {appearance}. {d}. {SHEET_STYLE}",
                        style=style,
                        identities=[IdentityRef(
                            character_id=character.id, appearance=appearance,
                            reference_image=reference,
                        )],
                        seed=s,
                    ),
                    path,
                ).meta,
            )
            sheet.append(entry.path)
        return sheet

    def _store_embedding(self, bible, character, vector: list[float], cohesion: float) -> str:
        entry = self.cache.produce(
            kind="cast.embedding",
            deps={"character": _appearance_hash(character)},
            params={"dims": len(vector)},
            ext=".json",
            build=lambda path: path.write_text(
                json.dumps({"character_id": character.id, "cohesion": round(cohesion, 4),
                            "vector": vector}),
                encoding="utf-8",
            ) and None,
        )
        return entry.path


def load_embedding(path: str | Path) -> list[float]:
    """Read a reference embedding back. The gate scores against this."""
    return json.loads(Path(path).read_text(encoding="utf-8"))["vector"]


# --------------------------------------------------------------------------
# vector helpers -- 64 floats, so the standard library is plenty
# --------------------------------------------------------------------------

def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _mean_vector(vectors: list[list[float]]) -> list[float]:
    count = len(vectors) or 1
    return [sum(values) / count for values in zip(*vectors)]


def _mean_pairwise(vectors: list[list[float]]) -> float:
    """How much the sheet agrees with itself."""
    if len(vectors) < 2:
        return 1.0
    pairs = [
        _cosine(vectors[i], vectors[j])
        for i in range(len(vectors))
        for j in range(i + 1, len(vectors))
    ]
    return sum(pairs) / len(pairs)


def _seed(character_id: str, tag: str, index: int) -> int:
    from ..hashing import content_hash
    return int(content_hash([character_id, tag, index], strip_volatile=False)[:8], 16) % 2**31


def _appearance_hash(character: Character) -> str:
    """Casting depends on who they are, not on the locks it is about to write."""
    from ..hashing import content_hash
    return content_hash([character.id, character.name, character.canon.model_dump()])


def _style_hash(style: StyleLock) -> str:
    from ..hashing import content_hash
    return content_hash(style.model_dump())
