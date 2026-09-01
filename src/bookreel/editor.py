"""Turning the edit decision list into an actual film.

Transitions are a Director decision recorded per shot, not an ffmpeg default, so
this module honours what the bible says rather than crossfading everything.

Two passes. First each shot becomes a normalised intermediate: exact duration,
exact size, exact frame rate, always with an audio track. Because they all share
codec parameters, runs of straight cuts then join with the concat demuxer
without re-encoding. Only dissolves need a filter, and there are few of them --
typically one per chapter.

Every intermediate is cached, so re-cutting a film after a change re-encodes
only the shots that changed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .bible.models import Line, Shot, Transition
from .bible.store import Bible
from .cache import AssetCache

AUDIO_RATE = 48000


class FFmpegError(RuntimeError):
    pass


@dataclass
class Piece:
    """One encoded shot, with the duration the file actually has.

    Video is frame-exact, but AAC quantises to 21ms frames, so a segment always
    runs a hair long. Across dozens of shots that adds up, and a subtitle clock
    built from intended durations drifts off the picture. The measured figure is
    the one everything downstream counts with.
    """

    shot: Shot
    path: Path
    duration_s: float


@dataclass
class RenderReport:
    path: str
    duration_s: float
    shots: int
    segments: int
    dissolves: int
    subtitles: str | None = None
    scored: bool = False
    warnings: list[str] = field(default_factory=list)


def ffmpeg_available(binary: str = "ffmpeg") -> tuple[bool, str]:
    found = shutil.which(binary)
    if not found:
        return False, f"{binary} not on PATH. Install it with: brew install ffmpeg"
    try:
        out = subprocess.run(
            [binary, "-version"], capture_output=True, text=True, timeout=10, check=True
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return False, f"{binary} found but not runnable: {exc}"
    return True, out.stdout.splitlines()[0]


def probe_duration(path: Path | str, binary: str = "ffmpeg") -> float | None:
    """What the file actually runs for. Trust the container, not the plan."""
    probe = "ffprobe" if binary == "ffmpeg" else binary.replace("ffmpeg", "ffprobe")
    if not shutil.which(probe):
        return None
    result = subprocess.run(
        [probe, "-v", "error", "-show_entries", "format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return None
    try:
        return float(json.loads(result.stdout)["format"]["duration"])
    except (KeyError, ValueError, json.JSONDecodeError):
        return None


def _run(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-12:])
        raise FFmpegError(f"ffmpeg failed:\n{' '.join(command[:6])} ...\n{tail}")


class Editor:
    """Cuts the film from what the bible says."""

    name = "editor"

    def __init__(
        self,
        bible: Bible,
        cache: AssetCache,
        run_dir: Path | str,
        *,
        binary: str = "ffmpeg",
        dissolve_s: float = 0.7,
    ) -> None:
        self.bible = bible
        self.cache = cache
        self.run_dir = Path(run_dir)
        self.binary = binary
        self.dissolve_s = dissolve_s

    # -- public ------------------------------------------------------------

    def mix_bed(self, film: Path, bed: Path, out: Path) -> None:
        """Lay the ambience and score under the film, ducked beneath speech.

        Sidechain compression keys the bed off the dialogue track, so the bed
        steps back when someone talks and returns when they stop. Without it a
        bed at a level you can hear buries the narration, and a bed quiet
        enough to be safe is not worth having.

        The whole mix is then normalised to -14 LUFS, which is what the design
        asked for and what streaming platforms expect.
        """
        duration = probe_duration(film, self.binary) or 0.0
        graph = (
            # Trim or pad the bed to the film, so a rounding difference cannot
            # leave silence at the end or run past the last shot.
            f"[1:a]apad,atrim=0:{duration:.3f},asetpts=PTS-STARTPTS[bed];"
            "[bed][0:a]sidechaincompress="
            "threshold=0.03:ratio=8:attack=15:release=450:makeup=1[ducked];"
            "[0:a][ducked]amix=inputs=2:normalize=0:dropout_transition=0,"
            "loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
        )
        _run([
            self.binary, "-y", "-loglevel", "error",
            "-i", str(film), "-i", str(bed),
            "-filter_complex", graph,
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart", str(out),
        ])

    def render(self, out_path: Path | str | None = None, *, bed: Path | str | None = None) -> RenderReport:
        ok, detail = ffmpeg_available(self.binary)
        if not ok:
            raise FFmpegError(detail)

        out_path = Path(out_path or self.run_dir / "film.mp4")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        shots, warnings = self._renderable_shots()
        if not shots:
            raise FFmpegError("no shot has a clip or a keyframe to cut from")

        lines = {line.id: line for line in self.bible.all(Line)}
        pieces = [self._intermediate(shot, lines) for shot in shots]

        segments, dissolves = self._segment(pieces)
        work = self.run_dir / "work"
        work.mkdir(parents=True, exist_ok=True)

        joined = [
            self._concat([piece.path for piece in group], work / f"seg{index:03d}.mp4")
            for index, group in enumerate(segments)
        ]
        if len(joined) == 1:
            shutil.copy2(joined[0], out_path)
        else:
            self._crossfade(joined, [self._duration(group) for group in segments], out_path)

        scored = False
        if bed and Path(bed).exists():
            try:
                scored_path = self.run_dir / "work" / "scored.mp4"
                self.mix_bed(out_path, Path(bed), scored_path)
                shutil.move(str(scored_path), out_path)
                scored = True
            except FFmpegError as exc:
                warnings.append(f"bed not mixed, film kept: {exc}")

        subtitles = self._subtitles(pieces, lines, out_path.with_suffix(".srt"))
        nominal = round(
            sum(self._duration(group) for group in segments) - self.dissolve_s * dissolves, 3
        )
        actual = probe_duration(out_path, self.binary)
        if actual is not None and abs(actual - nominal) > 0.5:
            warnings.append(
                f"cut runs {actual:.2f}s against a nominal {nominal:.2f}s; "
                "subtitle timing is derived from the nominal figure"
            )
        return RenderReport(
            path=str(out_path), duration_s=round(actual if actual is not None else nominal, 3),
            shots=len(shots), segments=len(joined), dissolves=dissolves,
            subtitles=str(subtitles), scored=scored, warnings=warnings,
        )

    # -- pieces ------------------------------------------------------------

    def _renderable_shots(self) -> tuple[list[Shot], list[str]]:
        shots, warnings = [], []
        for shot in self.bible.all(Shot):
            if shot.clip_path or shot.keyframe_path:
                shots.append(shot)
            else:
                warnings.append(f"{shot.id}: nothing rendered, dropped from the cut")
        return shots, warnings

    def _intermediate(self, shot: Shot, lines: dict[str, Line]) -> Piece:
        """One shot, normalised. Cached, so re-cuts only touch what changed."""
        style = self.bible.meta.style
        duration = shot.duration_s or 2.0
        audio = next(
            (lines[lid].audio_path for lid in shot.line_ids
             if lid in lines and lines[lid].audio_path),
            None,
        )
        source = shot.clip_path or shot.keyframe_path
        is_still = not shot.clip_path

        entry = self.cache.produce(
            kind="segment",
            deps={"shot": shot.input_hash(), "source": source or "",
                  "audio": audio or "", "style": str(style.model_dump())},
            params={"duration_s": duration, "fps": style.fps,
                    "size": f"{style.width}x{style.height}", "dissolve": self.dissolve_s},
            ext=".mp4",
            build=lambda path: self._encode(path, source, audio, duration, is_still),
        )
        return Piece(shot, entry.file, float(entry.meta.get("actual_s") or duration))

    def _encode(
        self, out: Path, source: str, audio: str | None, duration: float, is_still: bool
    ) -> dict:
        """Encode one shot to an exact frame count.

        The video length is given as a frame count rather than a time, because
        a time has to be written as a decimal and 1/24s has no exact one. Fixing
        the frame count is what keeps nominal and actual duration equal, and
        therefore keeps the subtitles on the picture.
        """
        style = self.bible.meta.style
        width, height, fps = style.width, style.height, style.fps
        frames = max(1, round(duration * fps))
        exact = frames / fps

        command = [self.binary, "-y", "-loglevel", "error"]
        if is_still:
            command += ["-loop", "1", "-i", source]
        else:
            # Loop a short clip rather than freeze on its last frame.
            command += ["-stream_loop", "-1", "-i", source]

        if audio:
            command += ["-i", audio]
            audio_filter = f"[1:a]aresample={AUDIO_RATE},apad,atrim=0:{exact:.6f}[a]"
        else:
            command += ["-f", "lavfi", "-t", f"{exact:.6f}",
                        "-i", f"anullsrc=r={AUDIO_RATE}:cl=stereo"]
            audio_filter = f"[1:a]atrim=0:{exact:.6f}[a]"

        video_filter = (
            f"[0:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
            f"fps={fps},format=yuv420p,setpts=PTS-STARTPTS[v]"
        )
        command += [
            "-filter_complex", f"{video_filter};{audio_filter}",
            "-map", "[v]", "-map", "[a]",
            "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "160k", "-ar", str(AUDIO_RATE), "-ac", "2",
            "-movflags", "+faststart", str(out),
        ]
        _run(command)
        measured = probe_duration(out, self.binary)
        return {"duration_s": exact, "frames": frames, "actual_s": measured or exact}

    # -- joining -----------------------------------------------------------

    def _segment(self, pieces: list[Piece]) -> tuple[list[list[Piece]], int]:
        """Split into runs of straight cuts, divided where a dissolve is asked for."""
        segments: list[list[Piece]] = []
        dissolves = 0
        for index, piece in enumerate(pieces):
            starts_new = index > 0 and piece.shot.transition_in in (
                Transition.DISSOLVE, Transition.FADE_IN, Transition.MATCH_CUT
            )
            if starts_new and piece.shot.transition_in is not Transition.MATCH_CUT:
                dissolves += 1
            if not segments or starts_new:
                segments.append([])
            segments[-1].append(piece)
        return segments, dissolves

    @staticmethod
    def _duration(group: list[Piece]) -> float:
        return sum(piece.duration_s for piece in group)

    def _concat(self, paths: list[Path], out: Path) -> Path:
        """Straight cuts: the intermediates already match, so no re-encode."""
        if len(paths) == 1:
            shutil.copy2(paths[0], out)
            return out
        listing = out.with_suffix(".txt")
        listing.write_text(
            "".join(f"file '{path.resolve()}'\n" for path in paths), encoding="utf-8"
        )
        _run([
            self.binary, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
            "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(out),
        ])
        return out

    def _crossfade(self, segments: list[Path], durations: list[float], out: Path) -> None:
        """Chain the segments, dissolving between them.

        Video uses xfade, which overlaps each pair by `dissolve_s`. Audio cannot
        use acrossfade to match: chained, it comes out *longer* than the plain
        sum, which would leave the sound running late against the picture for
        the rest of the film. Instead each segment's audio is trimmed by exactly
        the overlap the video loses and then concatenated, with a short fade
        across the seam so the join is not a click. The two timelines then agree
        by construction rather than by hope.
        """
        measured = [probe_duration(segment, self.binary) or planned
                    for segment, planned in zip(segments, durations)]
        seam = min(self.dissolve_s, 0.25)

        command = [self.binary, "-y", "-loglevel", "error"]
        for segment in segments:
            command += ["-i", str(segment)]

        steps: list[str] = []

        video = "[0:v]"
        elapsed = measured[0]
        for index in range(1, len(segments)):
            offset = max(0.0, elapsed - self.dissolve_s)
            nxt = f"[v{index}]"
            steps.append(
                f"{video}[{index}:v]xfade=transition=fade:"
                f"duration={self.dissolve_s}:offset={offset:.6f}{nxt}"
            )
            video = nxt
            elapsed = offset + measured[index]

        audio_labels: list[str] = []
        for index, length in enumerate(measured):
            last = index == len(segments) - 1
            kept = length if last else max(0.05, length - self.dissolve_s)
            label = f"[at{index}]"
            chain = f"[{index}:a]atrim=0:{kept:.6f},asetpts=PTS-STARTPTS"
            if not last:
                chain += f",afade=t=out:st={max(0.0, kept - seam):.6f}:d={seam}"
            if index:
                chain += f",afade=t=in:st=0:d={seam}"
            steps.append(chain + label)
            audio_labels.append(label)
        steps.append(f"{''.join(audio_labels)}concat=n={len(audio_labels)}:v=0:a=1[aout]")

        command += [
            "-filter_complex", ";".join(steps), "-map", video, "-map", "[aout]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac", "-b:a", "160k", "-ar", str(AUDIO_RATE), "-ac", "2",
            "-movflags", "+faststart", str(out),
        ]
        _run(command)

    # -- subtitles ---------------------------------------------------------

    def _subtitles(self, pieces: list[Piece], lines: dict[str, Line], out: Path) -> Path:
        """Timed against the cut as encoded, not as planned."""
        blocks, clock, index = [], 0.0, 1
        for position, piece in enumerate(pieces):
            shot, duration = piece.shot, piece.duration_s
            # A dissolve overlaps its two segments, so the finished timeline is
            # shorter than the pieces laid end to end. Everything after a
            # dissolve sits earlier by exactly that overlap.
            if position and shot.transition_in in (Transition.DISSOLVE, Transition.FADE_IN):
                clock -= self.dissolve_s
            cursor = clock
            for line_id in shot.line_ids:
                line = lines.get(line_id)
                if not line or not line.duration_s:
                    continue
                start, end = cursor, cursor + line.duration_s
                speaker = ""
                if line.dialogue and line.speaker_id:
                    speaker = f"{line.speaker_id.upper()}: "
                blocks.append(
                    f"{index}\n{_stamp(start)} --> {_stamp(end)}\n{speaker}{line.text}\n"
                )
                cursor = end
                index += 1
            clock += duration
        out.write_text("\n".join(blocks), encoding="utf-8")
        return out


def _stamp(seconds: float) -> str:
    hours, rest = divmod(max(0.0, seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{int(secs):02d},{int((secs % 1) * 1000):03d}"
