# bookreel

Multi-agent pipeline that turns book text into an animated film.
Design: https://claude.ai/code/artifact/3d1760d8-1048-40cf-9d14-eef54f04c76e

## Try it

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,image]"
.venv/bin/python -m bookreel ingest corpus/lamplighter.txt --out runs/lamplighter
.venv/bin/python -m bookreel run runs/lamplighter --tier final   # holds at the story gate
.venv/bin/python -m bookreel approve runs/lamplighter            # holds at the pacing gate
.venv/bin/python -m bookreel approve runs/lamplighter            # cuts film.mp4 + film.srt
.venv/bin/python -m bookreel show runs/lamplighter
```

Re-cut without re-rendering (unchanged shots come from the cache):

```
.venv/bin/python -m bookreel cut runs/lamplighter --dissolve 0.7
```

Runs cost nothing: the default backends are local and deterministic, and the
budget's dollar cap defaults to zero, so anything that would spend money halts
the run instead.

## What is here

| Module | Role |
|---|---|
| `bible/models.py` | The Story Bible schema — the shared state every agent reads and writes |
| `bible/store.py` | Load, save, revision tracking, the audit log |
| `hashing.py` | Canonical serialisation; the basis of both revisions and caching |
| `cache.py` | Content-addressed asset cache keyed to bible records |
| `timing.py` | Speech duration estimation and frame arithmetic |
| `providers/base.py` | Backend protocols — no vendor is named above this line |
| `providers/fake.py` | Deterministic local backends; the whole pipeline runs with no API key |
| `agents/librarian.py` | Segments a source text into scenes at real boundaries |
| `agents/coverage.py` | Baseline cast, quote attribution, default shot coverage |
| `agents/refine.py` | Lore Keeper, Screenwriter, Director — local-model passes |
| `agents/casting.py` | Visual casting: turnaround sheets and the reference face |
| `providers/comfy.py` | Local image generation through ComfyUI |
| `providers/piper.py` | Local speech; the VCTK bank is 109 selectable voices |
| `providers/arcface.py` | Face embeddings, so identity is scored not assumed |
| `providers/ollama.py` | Local model over Ollama; no paid API anywhere |
| `editor.py` | ffmpeg mux: normalised shots, real transitions, subtitles |
| `run/state.py` | Graph state, budget ledger, gate reports |
| `run/gates.py` | Gates and the escalating retry ladder |
| `run/graph.py` | The LangGraph graph: tier ladder, scene fan-out, human gates |
| `run/runner.py` | The Showrunner — drives, holds, resumes, reports |

## The local model

Refinement runs against Ollama on `localhost:11434`. It is optional: with no
model the rule-based baseline stands and the run still finishes.

```
ollama pull qwen2.5:7b
.venv/bin/python -m bookreel run runs/x --tier final --model qwen2.5:7b
.venv/bin/python -m bookreel run runs/x --tier final --no-model   # baseline only
```

Three passes, none of which create records — they revise what the baseline laid
down, each edit tagged with its author:

| Pass | What it adds over the baseline |
|---|---|
| Lore Keeper | Appearance aggregated across the whole book; names each scene's setting and merges repeats into one location |
| Screenwriter | Turns prose beats into what the camera sees |
| Director | Chooses size, angle and move per shot, and who is on camera |

Measured against the rule-based baseline on the test corpus, the Director pass
gives 5 distinct shot sizes against 4, and 29 close shots against 15. Four of
eleven batches were rejected as degenerate and kept the baseline. It is an
improvement, not a transformation — film direction is near the ceiling of what
a 7B model does well.

Nothing a model says is taken on trust:

- Evidence quotes are located in the source and dropped if they are not there.
- Ages are **read out of the verified quotes**, not taken from the model's own
  field. "Six years younger" is a difference, and a model reports it as `6`
  every time; a wrong age would go on to steer every image of that character.
- An `on_camera_speaker` who is not in the shot, or who does not speak in it, is
  discarded — that flag drives lip-sync, so it has to be true.
- A Director batch that has stopped choosing and started repeating itself is
  rejected wholesale and the baseline is kept for those shots.

Calls are cached by input hash and by prompt version, because a local model is
slow and a re-run should not re-ask it.

### Writing a response schema for a local model

Three things cost real debugging time and are easy to hit again:

1. **Field order is reasoning order.** A schema-constrained decoder fills fields
   in declaration order, so anything requiring thought must come *after* the
   evidence for it. With the attributes first, the model answered `null` to all
   of them and recorded what it had found in the evidence notes instead.
2. **A defaulted field is not answered.** Pydantic leaves fields with defaults
   out of the schema's `required` list, and what is not required gets skipped.
   Every response-schema field is required.
3. **Do not demand a type the prose does not use.** `age: int` made the model
   answer `null` to "He was seventy-one" *and then abandon the rest of the
   sheet*. It is a string now, parsed on our side.

## Visual casting

Casting runs once per character, before a single shot is rendered, and produces
the two artifacts every later generation is conditioned on and judged against:

1. Generate a handful of portraits from the character card.
2. Keep the **medoid** — the candidate most similar to all the others. That is
   the face this prompt most typically produces, so it is the one the model will
   be most willing to produce again. No human and no second model needed.
3. Build a turnaround sheet from it: angles and expressions under flat light,
   each image conditioned on the chosen face.
4. Discard any view that disagrees with the rest of the sheet — one bad take
   should not disqualify a face — and average what is left into the reference
   embedding.
5. If the sheet still does not agree with itself, refuse to lock and say so.

The gate then scores every keyframe against that reference, so the same
embedding both conditions the sampler and judges the result.

## Local image generation

```
bookreel doctor                          # what is installed, and what each gap costs
bookreel style runs/x --preset lightning # sampler settings the LoRA requires
bookreel run runs/x --image-backend comfy --candidates 3
```

Model files go in two different places:

| File | Goes in |
|---|---|
| `sd_xl_base_1.0.safetensors` | `ComfyUI/models/checkpoints/` |
| `sdxl_lightning_4step_lora.safetensors` | `ComfyUI/models/loras/` |

A step-distilled LoRA is not a drop-in speed-up: SDXL-Lightning is trained for
4 steps with classifier-free guidance **off**, and running it at the stock 30
steps and CFG 5.5 produces a washed-out mess. `--preset lightning` sets the
whole pairing — steps, CFG, sampler, scheduler and the LoRA — and records it in
the bible, so it is a property of the film rather than something to remember.

`providers/comfy.py` drives a local ComfyUI over HTTP. Without ComfyUI the run
still completes on the placeholder renderer: the pictures are worse, and every
timing, gate and transition is identical.

The workflow uses **core ComfyUI nodes only**, except for the identity lock,
which needs the `ComfyUI_IPAdapter_plus` pack plus two model files:

| File | Goes in | Size |
|---|---|---|
| `ip-adapter-plus-face_sdxl_vit-h.safetensors` | `models/ipadapter/` | 808 MB |
| `model.safetensors` → rename `CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors` | `models/clip_vision/` | 2.4 GB |

Both from [h94/IP-Adapter](https://huggingface.co/h94/IP-Adapter). The second is
not named "CLIP-ViT-H" at the source — it is `models/image_encoder/model.safetensors`,
renamed on save.

### The identity floor is measured, not chosen

A fixed threshold was wrong three times running: 0.70 against the placeholder
backend, 0.45 against 1024x576 frames, wrong again at 1344x768 where the whole
distribution sits ~0.115 lower. Each time it silently became either a rubber
stamp or a rejection machine.

Two things now derive it instead.

**Per character, from measured separation.** Casting takes the highest score any
*other* character's rendered frame achieves against this reference, and sits
just above it. On the test corpus that gives Elena 0.413, Marcus 0.434, Ferris
0.300 — reproducing by rule the 0.414 that had been measured by hand.

**Per frame, from face size.** Identity falls off with how much of the frame a
face fills: median 0.578 above a tenth of the frame, 0.450 between a
twenty-fifth and a tenth, 0.419 below. The gate scales its bar by the square
root of that ratio, which halved rejections on the finished film (24% to 12%,
about 1.5 renders per shot down to 1.2).

Scaling uses the **measured** face area, not the Director's shot size. Nominal
size turned out not to predict it at all — a nominal wide averaged 7.3% face
area against a close-up's 9.5% — because the renderer only loosely honours
requested framing. Worth knowing on its own.

### Why the adapter is not optional

Holding one character across three shots, ArcFace cosine, floor 0.55:

| Setup | Shot-to-shot |
|---|---|
| Prompt only | **0.074** |
| Adapter, `style and composition` / `V only` | 0.433 |
| Adapter, `linear` / `K+V`, whole portrait | 0.623 |
| **Adapter, `linear` / `K+V`, face crop** | **0.859** |

Prompt-only scores 0.074 — barely above two *different* characters, which
measure 0.030. Repeating a description does not produce the same person.

Two settings did most of the work. `style and composition` transfers the *look*
of the reference rather than the person in it, which is a different job;
`linear` / `K+V` is what carries identity. And the reference is **cropped to the
head**: given a whole portrait the adapter absorbs its backdrop too, so a
reference shot against plain grey pulls that grey into every scene it steers. At
weight 1.0 with an uncropped portrait, a kitchen loses its window and sink.
Cropping fixed both problems at once — identity 0.62 to 0.86, and locations
intact from close-up to wide.

Frames cost roughly twice as long with the adapter on: ~30s becomes ~55s at
1024x768 on an M4.

## Local speech

Piper, on onnxruntime rather than torch, so it costs no heavy dependency. The
multi-speaker VCTK model *is* the casting bank the design asks for: 109 voices
addressed by id, chosen once per character and then fixed in the bible. The
narrator is deliberately a different model, because a narrator who shares a
timbre with someone in the room sounds like they are in it.

```
python -m piper.download_voices en_GB-vctk-medium en_GB-cori-high
```

Synthesis is fast enough not to matter: 11 seconds of speech in 2.3 seconds.
Duration is always read back off the written file, never estimated, because shot
lengths are cut to it.

## The ladder

`--tier storyboard` renders keyframes and speech only. `--tier animatic` adds
clips. `--tier final` adds lip-sync and the edit list, and is the only tier that
passes the pacing gate. Each tier ends when its own deliverable exists, so a
storyboard run cannot fall through into paying for video.

## Design invariants

These are load-bearing. Tests assert each one.

1. **No agent is handed the book.** Agents read records. Context size is
   independent of source length.
2. **Re-running an agent that produces the same answer invalidates nothing.**
   Bookkeeping fields are excluded from the content hash, so retries are free.
3. **Every canonical fact carries the source span that justifies it**, so a
   human reviewing a character card can see what the model read.
4. **Audio is measured, never estimated,** once it exists; the measurement sets
   the shot length.
5. **Identity is a trained artifact, not an adjective** — and therefore
   scoreable. The same face embedding conditions the sampler and judges it.
6. **A cache key never includes what the render writes back.** Records separate
   `content_hash` (what it is, drives revisions) from `input_hash` (what it was
   built from, drives cache keys), or every asset invalidates itself.
7. **The store owns its records.** Reads return copies, so an agent's edit
   cannot vanish and parallel branches cannot see each other's half-writes.
8. **A shot is a whole number of frames**, and the subtitle clock is built from
   measured segment durations, not intended ones. Both exist because per-shot
   rounding accumulates into visible drift over a few minutes.

## Next step

Ferris scores **0.031** against his own reference across the finished film —
the same score two different people get — while Elena manages 0.572 and Marcus
0.417. His turnaround sheet cohered fine at 0.56, so something between casting
and rendering loses him specifically. That is a bug, not a limitation, and it is
worth finding before anything new is added.

After that, in order of value per hour: **Sound** (ambience and a music bed;
ffmpeg work, no model, no GPU), then **ControlNet depth plates** for the
location lock (`models/controlnet/` is already empty and waiting).

Real image-to-video is the one open question — Wan/SVD/CogVideoX on 16 GB, when
SDXL alone already reaches 11 GB of swap, may simply not fit. Test feasibility
before committing to it.

## Previous next step

Run `runs/v2` again. Speech and the LLM passes are already cached, so they cost
nothing; casting and keyframes re-run:

```
rm -rf runs/v2/bible && bookreel ingest corpus/lamplighter.txt --out runs/v2
bookreel style runs/v2 --preset lightning --size 1024x576
bookreel run runs/v2 --tier final --candidates 1
```

Expect roughly 75 minutes. Watch two things: whether all three characters lock
this time, and how many renders casting spends getting there — the first attempt
burned 50 images to lock one face.

### Known rough edges

**ComfyUI thrashes models.** SDXL, CLIP-ViT-H and the IPAdapter do not all stay
resident in 16 GB, so a job whose configuration differs from the last one pays a
reload. Adapter frames cost ~58s against ~40s without, and some of that gap is
reloading rather than diffusing. Scenes render in parallel, which interleaves
adapter and non-adapter work and makes the switching worse; ordering shots so
the two batch together would help.

**Time estimates have been consistently optimistic** because they counted
diffusion only. A full run is LLM passes, speech, casting, keyframes, clips and
the mux — on the first real attempt that was 3h20m against a 90-minute estimate.

## Previously the next step

Install ComfyUI + SDXL (see above), then `bookreel doctor` to confirm, then:

```
bookreel run runs/x --tier storyboard --image-backend comfy --candidates 3
```

**Do the real keyframes before the identity loop.** Three of the four locks
already work with core nodes — style, location plate, continuity chain — so this
gives a populated film to look at first.

**Then the face embedder.** `FakeFace` reads identity out of PNG metadata that
the placeholder renderer writes. Real SDXL images will not have it, so it
returns near-random vectors: casting cohesion fails and every identity gate
becomes noise. Closing that needs `insightface` + `onnxruntime` (ArcFace, which
is what the design specified) behind the existing `FaceEmbedder` protocol, plus
the ComfyUI IPAdapter Plus pack for the conditioning half.

## Not built yet

**Per-character LoRAs.** Training one on 16 GB of unified memory is impractical;
IP-Adapter FaceID gives most of the identity lock without it.

**Music and ambience.** The Sound agent places nothing yet; the mix is dialogue
and narration over silence.
