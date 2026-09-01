"""Command line entry point.

Every command operates on a run directory: a bible plus its asset cache. Nothing
is hidden in memory between commands, which is what makes a run resumable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agents import Librarian
from .bible import Bible, Character, Line, Location, Scene, Shot
from .cache import AssetCache
from .editor import Editor, FFmpegError, ffmpeg_available
from .providers.comfy import (
    DEFAULT_CHECKPOINT, STYLE_PRESETS, ComfyUIBackend, apply_preset, check_bucket,
)
from .providers.ollama import DEFAULT_MODEL, OllamaLLM
from .run import Budget, Showrunner, Studio, Tier


def _run_paths(root: Path) -> tuple[Path, Path]:
    return root / "bible", root / "cache"


def cmd_ingest(args: argparse.Namespace) -> int:
    source = Path(args.source)
    if not source.exists():
        print(f"no such source text: {source}", file=sys.stderr)
        return 1

    bible_dir, _ = _run_paths(Path(args.out))
    if bible_dir.exists() and not args.force:
        print(f"{bible_dir} already exists; pass --force to re-ingest", file=sys.stderr)
        return 1

    bible = (
        Bible(bible_dir)
        if bible_dir.exists()
        else Bible.create(bible_dir, title=args.title or source.stem, source_path=source)
    )
    scenes = Librarian(
        target_words=args.target_words, max_words=args.max_words
    ).ingest(bible)

    text = bible.source_text()
    print(f"\n{bible.meta.title}  —  {bible.meta.source_words} words  →  {len(scenes)} scenes\n")
    print(f"  {'id':6} {'chapter':16} {'words':>6}  {'boundary':17} opening")
    print(f"  {'-' * 6} {'-' * 16} {'-' * 6}  {'-' * 17} {'-' * 40}")
    for scene in scenes:
        opening = " ".join(scene.span.slice(text).split())[:40]
        print(
            f"  {scene.id:6} {(scene.chapter or '-'):16} "
            f"{len(scene.span.slice(text).split()):6}  {scene.boundary_reason:17} {opening}…"
        )
    print(f"\nbible written to {bible.root}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    bible_dir, cache_dir = _run_paths(Path(args.run))
    if not bible_dir.exists():
        print(f"no bible at {bible_dir}", file=sys.stderr)
        return 1

    bible = Bible(bible_dir)
    print(f"\n{bible.meta.title}")
    print(f"  source     {bible.meta.source_path or '-'} ({bible.meta.source_words} words)")
    print(f"  look       {bible.meta.style.look}")
    print(f"  format     {bible.meta.style.width}x{bible.meta.style.height} @ {bible.meta.style.fps}fps\n")

    for model in (Character, Location, Scene, Line, Shot):
        count = bible.count(model)
        print(f"  {model.kind:12} {count:5}")

    unlocked = [c.name for c in bible.all(Character) if not c.visual.is_locked]
    uncast = [c.name for c in bible.all(Character) if not c.voice.is_cast]
    if unlocked:
        print(f"\n  awaiting visual lock: {', '.join(unlocked)}")
    if uncast:
        print(f"  awaiting voice cast:  {', '.join(uncast)}")

    if cache_dir.exists():
        cache = AssetCache(cache_dir)
        print(f"\n  cache        {len(cache)} objects, {cache.total_bytes() / 1e6:.1f} MB")
        for kind, count in cache.by_kind().items():
            print(f"    {kind:10} {count:5}")
    print()
    return 0


def cmd_history(args: argparse.Namespace) -> int:
    bible_dir, _ = _run_paths(Path(args.run))
    entries = Bible(bible_dir).history(kind=args.kind, record_id=args.id)
    if not entries:
        print("no history recorded")
        return 0
    print(f"\n  {'when':20} {'record':22} {'rev':>3}  {'by':14} reason")
    for entry in entries[-args.limit :]:
        stamp = entry.at.strftime("%Y-%m-%d %H:%M:%S")
        print(
            f"  {stamp:20} {entry.kind + '/' + entry.id:22} {entry.rev:3}  "
            f"{entry.by:14} {entry.reason}"
        )
    print()
    return 0


def _report(result) -> None:
    for notice in result.notices:
        print(f"  · {notice}")
    if result.counts:
        print("\n  produced   " + "  ".join(f"{k}={v}" for k, v in sorted(result.counts.items())))
    if result.spend:
        print("  spend      " + "  ".join(f"{k}={v}" for k, v in sorted(result.spend.items())))
    if result.failed_gates:
        print(f"  gates      {result.failed_gates} rejected candidates")
    if result.escalations:
        print(f"  escalated  {result.escalations} shots need a human")


def _show_gate(result) -> None:
    gate = result.awaiting
    print(f"\n  HELD AT THE {gate.gate.upper()} GATE")
    for key, value in gate.summary.items():
        print(f"    {key:12} {value}")
    print("\n  approve with:  bookreel approve <run>")
    print("  reject with:   bookreel reject <run> --note '...'")


def _studio(args) -> Studio:
    return Studio(
        Path(args.run),
        candidates=getattr(args, "candidates", 8),
        model=None if getattr(args, "no_model", False) else getattr(args, "model", None),
        host=getattr(args, "ollama_host", None),
        image_backend=getattr(args, "image_backend", "auto"),
        comfy_host=getattr(args, "comfy_host", None),
        checkpoint=getattr(args, "checkpoint", DEFAULT_CHECKPOINT),
        face_backend=getattr(args, "face_backend", "auto"),
        speech_backend=getattr(args, "speech_backend", "auto"),
        casting=not getattr(args, "no_casting", False),
    )


def cmd_run(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    if not (run_dir / "bible").exists():
        print(f"no bible at {run_dir / 'bible'}; run `bookreel ingest` first", file=sys.stderr)
        return 1

    show = Showrunner(_studio(args), thread_id=args.thread)
    budget = Budget(max_usd=args.max_usd, max_gpu_seconds=args.max_gpu_seconds)
    print(f"\n  running {run_dir.name} to tier '{args.tier}'\n")
    result = show.start(Tier(args.tier), budget=budget)
    _report(result)
    if result.awaiting:
        _show_gate(result)
        return 2
    if result.halted:
        print(f"\n  HALTED: {result.halted}\n")
        return 3
    print(f"\n  done. edit list: {result.final_cut}\n")
    return 0


def _continue(args, approved: bool) -> int:
    show = Showrunner(_studio(args), thread_id=args.thread)
    result = show.approve(note=args.note) if approved else show.reject(note=args.note)
    print()
    _report(result)
    if result.awaiting:
        _show_gate(result)
        return 2
    if result.halted:
        print(f"\n  HALTED: {result.halted}\n")
        return 3
    print(f"\n  done. edit list: {result.final_cut}\n")
    return 0


def cmd_approve(args: argparse.Namespace) -> int:
    return _continue(args, True)


def cmd_reject(args: argparse.Namespace) -> int:
    return _continue(args, False)


def cmd_resume(args: argparse.Namespace) -> int:
    """Continue a run that was interrupted or died. Nothing already done repeats."""
    show = Showrunner(_studio(args), thread_id=args.thread)
    result = show.resume()
    print()
    _report(result)
    if result.awaiting:
        _show_gate(result)
        return 2
    print(f"\n  done. edit list: {result.final_cut}\n")
    return 0


def cmd_cut(args: argparse.Namespace) -> int:
    """Re-cut without re-rendering. Unchanged shots come from the cache."""
    available, detail = ffmpeg_available()
    if not available:
        print(f"  {detail}", file=sys.stderr)
        return 1

    studio = Studio(Path(args.run), model=None)
    try:
        report = Editor(
            studio.bible, studio.cache, studio.run_dir, dissolve_s=args.dissolve
        ).render(args.out)
    except FFmpegError as exc:
        print(f"  {exc}", file=sys.stderr)
        return 1

    print(f"\n  {report.path}")
    print(f"    {report.shots} shots, {report.segments} segments, "
          f"{report.dissolves} dissolves")
    print(f"    {report.duration_s:.1f}s")
    print(f"    subtitles: {report.subtitles}")
    for warning in report.warnings[:5]:
        print(f"    warn: {warning}")
    print()
    return 0


def cmd_style(args: argparse.Namespace) -> int:
    """Set the style lock: one sampler, one look, for the whole film."""
    bible_dir, _ = _run_paths(Path(args.run))
    if not bible_dir.exists():
        print(f"no bible at {bible_dir}", file=sys.stderr)
        return 1

    bible = Bible(bible_dir)
    meta = bible.meta
    if args.preset:
        apply_preset(meta.style, args.preset)
    if args.look:
        meta.style.look = args.look
    if args.lora is not None:
        meta.style.lora_path = args.lora or None
    if args.size:
        try:
            width, height = (int(part) for part in args.size.lower().split("x"))
        except ValueError:
            print(f"--size wants WIDTHxHEIGHT, got {args.size!r}", file=sys.stderr)
            return 1
        meta.style.width, meta.style.height = width, height
        warning = check_bucket(width, height)
        if warning:
            print(f"\n  warning: {warning}", file=sys.stderr)

    bible.put(meta, by="human", reason=f"style lock set ({args.preset or 'manual'})")
    style = bible.meta.style
    print(f"\n  {style.width}x{style.height} @ {style.fps}fps")
    print(f"  sampler    {style.sampler} / {style.scheduler}, {style.steps} steps, cfg {style.cfg}")
    print(f"  lora       {style.lora_path or '-'} @ {style.lora_weight}")
    print(f"  look       {style.look}")
    print(f"  negative   {style.negative_prompt[:66]}...\n")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Report what is installed and what each missing piece costs you."""
    print()
    ok = True

    available, detail = ffmpeg_available()
    print(f"  {'OK  ' if available else 'MISS'}  ffmpeg      {detail}")
    if not available:
        print("        without it: no mp4 is cut; the edit list is still written")
        ok = False

    status = OllamaLLM(args.model).availability()
    print(f"  {'OK  ' if status.ok else 'MISS'}  ollama      {status.reason}")
    if not status.ok:
        print("        without it: rule-based casting and coverage are used instead")

    engine = ComfyUIBackend(host=args.comfy_host or "http://127.0.0.1:8188",
                            checkpoint=args.checkpoint, timeout=5).availability()
    print(f"  {'OK  ' if engine.ok else 'MISS'}  comfyui     {engine.reason}")
    if not engine.ok:
        print("        without it: keyframes are placeholder panels, timings still real")
    print()
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bookreel", description="Turn book text into an animated film."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="segment a source text into scenes")
    ingest.add_argument("source", help="path to a plain-text book")
    ingest.add_argument("--out", required=True, help="run directory")
    ingest.add_argument("--title")
    ingest.add_argument("--target-words", type=int, default=320)
    ingest.add_argument("--max-words", type=int, default=650)
    ingest.add_argument("--force", action="store_true")
    ingest.set_defaults(func=cmd_ingest)

    show = sub.add_parser("show", help="summarise a run")
    show.add_argument("run")
    show.set_defaults(func=cmd_show)

    history = sub.add_parser("history", help="who changed what, and why")
    history.add_argument("run")
    history.add_argument("--kind")
    history.add_argument("--id")
    history.add_argument("--limit", type=int, default=40)
    history.set_defaults(func=cmd_history)

    style = sub.add_parser("style", help="set the style lock for a run")
    style.add_argument("run")
    style.add_argument("--preset", choices=sorted(STYLE_PRESETS),
                       help="sampler settings a checkpoint or step-distilled LoRA needs")
    style.add_argument("--look", help="the one look, e.g. 'photoreal, 35mm anamorphic'")
    style.add_argument("--lora", help="style LoRA filename, or '' to clear")
    style.add_argument("--size", help="WIDTHxHEIGHT, e.g. 1344x768")
    style.set_defaults(func=cmd_style)

    doctor = sub.add_parser("doctor", help="check which local engines are available")
    doctor.add_argument("--model", default=DEFAULT_MODEL)
    doctor.add_argument("--comfy-host", default=None)
    doctor.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    doctor.set_defaults(func=cmd_doctor)

    cut = sub.add_parser("cut", help="mux a rendered run into an mp4")
    cut.add_argument("run")
    cut.add_argument("--out", default=None)
    cut.add_argument("--dissolve", type=float, default=0.7)
    cut.set_defaults(func=cmd_cut)

    for name, help_text, func in (
        ("run", "render a run up to a tier", cmd_run),
        ("approve", "approve the gate a run is held at", cmd_approve),
        ("reject", "reject the gate a run is held at", cmd_reject),
        ("resume", "continue an interrupted or crashed run", cmd_resume),
    ):
        sub_parser = sub.add_parser(name, help=help_text)
        sub_parser.add_argument("run")
        sub_parser.add_argument("--thread", default="main")
        sub_parser.add_argument("--candidates", type=int, default=8)
        sub_parser.add_argument(
            "--model", default=DEFAULT_MODEL,
            help="local Ollama model for the refinement passes",
        )
        sub_parser.add_argument("--ollama-host", default=None)
        sub_parser.add_argument(
            "--no-model", action="store_true",
            help="skip refinement entirely and keep the rule-based baseline",
        )
        sub_parser.add_argument(
            "--image-backend", choices=["auto", "comfy", "fake"], default="auto",
            help="auto uses ComfyUI when it is running, placeholders otherwise",
        )
        sub_parser.add_argument("--comfy-host", default=None)
        sub_parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
        sub_parser.add_argument(
            "--face-backend", choices=["auto", "arcface", "fake"], default="auto")
        sub_parser.add_argument(
            "--speech-backend", choices=["auto", "piper", "fake"], default="auto")
        sub_parser.add_argument(
            "--no-casting", action="store_true",
            help="skip visual casting (use until identity conditioning is wired)")
        if name == "run":
            sub_parser.add_argument(
                "--tier", choices=[t.value for t in Tier], default=Tier.STORYBOARD.value
            )
            sub_parser.add_argument("--max-usd", type=float, default=0.0)
            sub_parser.add_argument("--max-gpu-seconds", type=float, default=3600.0)
        else:
            sub_parser.add_argument("--note", default="")
        sub_parser.set_defaults(func=func)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
