"""Local image generation through ComfyUI.

ComfyUI runs on the user's own machine and costs nothing to call, which is the
only reason it is here rather than a hosted image API.

The workflow this builds uses **core ComfyUI nodes only** -- checkpoint loader,
CLIP encode, sampler, VAE, save. No custom node packs, so it runs against a
stock install. Identity conditioning (IP-Adapter, ControlNet) is a strictly
additive change to `build_workflow` once we know which packs are present.

Consistency without an adapter still has three of the four locks from the
design: the style lock (one sampler, one CFG, one negative prompt for the whole
film), the location plate reused per scene, and the continuity chain, which is
img2img from the previous shot's frame. The identity lock is the one that wants
an adapter, and the face gate keeps reporting honestly either way.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .base import ImageRequest, ImageResult

DEFAULT_HOST = "http://127.0.0.1:8188"
# Sensible on 16 GB of unified memory: SDXL fits, anything larger does not.
DEFAULT_CHECKPOINT = "sd_xl_base_1.0.safetensors"

# The identity lock. These need the ComfyUI_IPAdapter_plus node pack, which is
# the one place this file steps outside core ComfyUI -- deliberately, because
# prompt-only consistency measures no better than two different people.
DEFAULT_IPADAPTER = "ip-adapter-plus-face_sdxl_vit-h.safetensors"
DEFAULT_CLIP_VISION = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"

# Step-distilled LoRAs are not a drop-in speed-up: they are trained for a
# specific step count and for classifier-free guidance switched off. Running
# SDXL-Lightning at the stock 30 steps and CFG 5.5 produces a washed-out mess,
# so the settings travel with the choice of LoRA rather than being left to
# whoever remembers.
STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "sdxl": {
        "steps": 30, "cfg": 5.5, "sampler": "dpmpp_2m_sde",
        "scheduler": "karras", "lora_path": None, "lora_weight": 0.0,
    },
    "lightning": {
        "steps": 4, "cfg": 1.0, "sampler": "euler",
        "scheduler": "sgm_uniform",
        "lora_path": "sdxl_lightning_4step_lora.safetensors", "lora_weight": 1.0,
    },
    "lightning8": {
        "steps": 8, "cfg": 1.0, "sampler": "euler",
        "scheduler": "sgm_uniform",
        "lora_path": "sdxl_lightning_8step_lora.safetensors", "lora_weight": 1.0,
    },
}


@dataclass
class Availability:
    ok: bool
    reason: str = ""
    checkpoints: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.ok


class ComfyError(RuntimeError):
    pass


class ComfyUIBackend:
    """A `TextToImage` that runs on localhost."""

    name = "comfyui"

    def __init__(
        self,
        *,
        host: str = DEFAULT_HOST,
        checkpoint: str = DEFAULT_CHECKPOINT,
        timeout: float = 600.0,
        poll_interval: float = 0.5,
        scheduler: str | None = None,
        ipadapter: str | None = DEFAULT_IPADAPTER,
        clip_vision: str | None = DEFAULT_CLIP_VISION,
    ) -> None:
        self.host = host.rstrip("/")
        self.checkpoint = checkpoint
        self.ipadapter = ipadapter
        self.clip_vision = clip_vision
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.scheduler = scheduler
        self.client_id = uuid.uuid4().hex
        self.generated = 0

    # -- availability ------------------------------------------------------

    def availability(self) -> Availability:
        try:
            self._get_json("/system_stats")
        except ComfyError as exc:
            return Availability(
                False,
                f"no ComfyUI at {self.host} ({exc}). Start it with: "
                "python main.py --listen 127.0.0.1",
            )
        try:
            info = self._get_json("/object_info/CheckpointLoaderSimple")
            names = info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
        except (ComfyError, KeyError, IndexError, TypeError):
            return Availability(True, "ComfyUI is up; could not list checkpoints", [])

        if self.checkpoint not in names:
            return Availability(
                False,
                f"checkpoint {self.checkpoint!r} not found. Available: "
                f"{', '.join(names) or 'none'}",
                list(names),
            )
        return Availability(True, f"ComfyUI ready with {self.checkpoint}", list(names))

    # -- generation --------------------------------------------------------

    def generate(self, request: ImageRequest, out: Path) -> ImageResult:
        init_name = None
        if request.init_image:
            init_name = self._upload(Path(request.init_image))

        # The reference face is uploaded like any other input image.
        reference_name = None
        reference = next(
            (ref.reference_image for ref in request.identities if ref.reference_image), None
        )
        if reference and self.ipadapter and self.clip_vision:
            reference_name = self._upload(Path(reference))

        workflow = build_workflow(
            request, checkpoint=self.checkpoint, scheduler=self.scheduler,
            init_image=init_name, reference_image=reference_name,
            ipadapter=self.ipadapter, clip_vision=self.clip_vision,
        )
        prompt_id = self._submit(workflow)
        images = self._await_images(prompt_id)
        if not images:
            raise ComfyError(f"ComfyUI returned no image for prompt {prompt_id}")

        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self._download(images[0]))
        self.generated += 1
        return ImageResult(
            path=str(out), seed=request.seed,
            meta={"backend": self.name, "checkpoint": self.checkpoint,
                  "prompt_id": prompt_id, "img2img": bool(init_name),
                  "identity_conditioned": bool(reference_name)},
        )

    def _submit(self, workflow: dict[str, Any]) -> str:
        payload = self._post_json(
            "/prompt", {"prompt": workflow, "client_id": self.client_id}
        )
        prompt_id = payload.get("prompt_id")
        if not prompt_id:
            raise ComfyError(f"ComfyUI rejected the workflow: {json.dumps(payload)[:300]}")
        return prompt_id

    def _await_images(self, prompt_id: str) -> list[dict[str, str]]:
        """Poll until the graph finishes.

        Polling rather than the websocket: one HTTP call every half second is
        nothing next to a diffusion step, and it keeps this file dependency-free.
        """
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            history = self._get_json(f"/history/{prompt_id}")
            entry = history.get(prompt_id)
            if entry:
                status = (entry.get("status") or {}).get("status_str")
                if status == "error":
                    raise ComfyError(f"ComfyUI errored: {json.dumps(entry.get('status'))[:300]}")
                found = [
                    image
                    for output in (entry.get("outputs") or {}).values()
                    for image in (output.get("images") or [])
                ]
                if found:
                    return found
            time.sleep(self.poll_interval)
        raise ComfyError(f"ComfyUI did not finish within {self.timeout:.0f}s")

    def _download(self, image: dict[str, str]) -> bytes:
        query = urllib.parse.urlencode({
            "filename": image.get("filename", ""),
            "subfolder": image.get("subfolder", ""),
            "type": image.get("type", "output"),
        })
        return self._request(urllib.request.Request(f"{self.host}/view?{query}"))

    def _upload(self, path: Path) -> str:
        """Put an init image where ComfyUI's LoadImage node can see it."""
        boundary = f"----bookreel{uuid.uuid4().hex}"
        body = b"".join([
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="image"; filename="{path.name}"\r\n'.encode(),
            b"Content-Type: application/octet-stream\r\n\r\n",
            path.read_bytes(),
            f"\r\n--{boundary}\r\n".encode(),
            b'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n',
            f"--{boundary}--\r\n".encode(),
        ])
        request = urllib.request.Request(
            f"{self.host}/upload/image", data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        payload = json.loads(self._request(request).decode("utf-8"))
        name = payload.get("name") or path.name
        subfolder = payload.get("subfolder") or ""
        return f"{subfolder}/{name}" if subfolder else name

    # -- transport ---------------------------------------------------------

    def _get_json(self, path: str) -> dict[str, Any]:
        raw = self._request(urllib.request.Request(f"{self.host}{path}"))
        return json.loads(raw.decode("utf-8"))

    def _post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.host}{path}", data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        return json.loads(self._request(request).decode("utf-8"))

    def _request(self, request: urllib.request.Request) -> bytes:
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            raise ComfyError(
                f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ComfyError(str(exc.reason)) from exc
        except (TimeoutError, json.JSONDecodeError) as exc:
            raise ComfyError(str(exc)) from exc


# --------------------------------------------------------------------------
# the workflow
# --------------------------------------------------------------------------

def build_workflow(
    request: ImageRequest,
    *,
    checkpoint: str,
    scheduler: str | None = None,
    init_image: str | None = None,
    reference_image: str | None = None,
    ipadapter: str | None = None,
    clip_vision: str | None = None,
) -> dict[str, Any]:
    """A stock SDXL graph, in ComfyUI's node format.

    Everything that must not vary between shots comes from the style lock:
    sampler, steps, CFG and the negative prompt. The prompt and the seed are the
    only things a shot is allowed to change, which is most of what keeps a film
    looking like one film.
    """
    style = request.style
    positive = ", ".join(
        part for part in (request.prompt.strip(), style.look.strip()) if part
    )

    # The style LoRA sits between the checkpoint and everything downstream, so
    # model and CLIP are taken from it when there is one. This is the same slot
    # a step-distilled LoRA occupies: global, fixed, never varied per shot.
    model_source: list[Any] = ["loader", 0]
    clip_source: list[Any] = ["loader", 1]

    graph: dict[str, Any] = {
        "loader": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": checkpoint},
        },
    }

    if style.lora_path:
        graph["style_lora"] = {
            "class_type": "LoraLoader",
            "inputs": {
                "lora_name": style.lora_path,
                "strength_model": style.lora_weight,
                "strength_clip": style.lora_weight,
                "model": ["loader", 0],
                "clip": ["loader", 1],
            },
        }
        model_source, clip_source = ["style_lora", 0], ["style_lora", 1]

    if reference_image and ipadapter and clip_vision:
        # The identity lock, injected through cross-attention rather than
        # through the prompt. The reference is the face casting chose, so the
        # embedding that steers the sampler is the one that later judges it.
        graph["ipa_model"] = {
            "class_type": "IPAdapterModelLoader",
            "inputs": {"ipadapter_file": ipadapter},
        }
        graph["ipa_clip"] = {
            "class_type": "CLIPVisionLoader", "inputs": {"clip_name": clip_vision},
        }
        graph["ipa_reference"] = {
            "class_type": "LoadImage", "inputs": {"image": reference_image},
        }
        graph["ipa"] = {
            "class_type": "IPAdapterAdvanced",
            "inputs": {
                "model": model_source,
                "ipadapter": ["ipa_model", 0],
                "image": ["ipa_reference", 0],
                "clip_vision": ["ipa_clip", 0],
                "weight": float(request.identities[0].adapter_weight),
                # Measured on the test corpus, holding one character across
                # three shots (higher is more alike, floor is 0.55):
                #   no adapter                          0.074
                #   "style and composition" / "V only"  0.433
                #   "linear" / "K+V"                    0.623
                # "style and composition" transfers the look of the reference,
                # not the person in it, which is a different job.
                "weight_type": "linear",
                "combine_embeds": "concat",
                "start_at": 0.0, "end_at": 1.0, "embeds_scaling": "K+V",
            },
        }
        model_source = ["ipa", 0]

    graph |= {
        "positive": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": positive, "clip": clip_source},
        },
        "negative": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": style.negative_prompt, "clip": clip_source},
        },
        "sampler": {
            "class_type": "KSampler",
            "inputs": {
                "seed": int(request.seed), "steps": style.steps, "cfg": style.cfg,
                "sampler_name": style.sampler,
                "scheduler": scheduler or style.scheduler,
                "denoise": 1.0,
                "model": model_source,
                "positive": ["positive", 0],
                "negative": ["negative", 0],
                "latent_image": ["latent", 0],
            },
        },
        "decode": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["sampler", 0], "vae": ["loader", 2]},
        },
        "save": {
            "class_type": "SaveImage",
            "inputs": {"images": ["decode", 0], "filename_prefix": "bookreel"},
        },
    }

    if init_image:
        # The continuity chain: this shot starts from the previous frame, at a
        # denoise low enough to keep the room and high enough to change the beat.
        graph["load_init"] = {
            "class_type": "LoadImage", "inputs": {"image": init_image},
        }
        graph["resize_init"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["load_init", 0], "width": style.width, "height": style.height,
                "upscale_method": "lanczos", "crop": "center",
            },
        }
        graph["latent"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["resize_init", 0], "vae": ["loader", 2]},
        }
        graph["sampler"]["inputs"]["denoise"] = float(request.init_denoise)
    else:
        graph["latent"] = {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": style.width, "height": style.height, "batch_size": 1},
        }

    return graph


def has_identity_conditioning(backend: Any) -> bool:
    """Whether this backend can actually hold a face across shots."""
    return bool(getattr(backend, "ipadapter", None) and getattr(backend, "clip_vision", None))


# The aspect ratios SDXL was trained on. Rendering off-bucket makes it repeat
# the subject -- two heads side by side in a close-up -- which no amount of
# prompting or identity conditioning fixes.
SDXL_BUCKETS: tuple[tuple[int, int], ...] = (
    (1024, 1024), (1152, 896), (896, 1152), (1216, 832), (832, 1216),
    (1344, 768), (768, 1344), (1536, 640), (640, 1536),
)


def nearest_bucket(width: int, height: int) -> tuple[int, int]:
    """The trained resolution closest in aspect ratio to what was asked for."""
    wanted = width / height
    return min(SDXL_BUCKETS, key=lambda wh: abs(wh[0] / wh[1] - wanted))


def check_bucket(width: int, height: int) -> str | None:
    """Warn when a size will make SDXL duplicate the subject."""
    if (width, height) in SDXL_BUCKETS:
        return None
    w, h = nearest_bucket(width, height)
    return (
        f"{width}x{height} is not an SDXL training bucket, which makes it "
        f"duplicate subjects in close shots. Nearest trained size: {w}x{h}."
    )


def apply_preset(style: Any, preset: str) -> Any:
    """Set the sampler settings a checkpoint or step-distilled LoRA requires."""
    if preset not in STYLE_PRESETS:
        raise KeyError(f"unknown preset {preset!r}; try {', '.join(STYLE_PRESETS)}")
    for field, value in STYLE_PRESETS[preset].items():
        setattr(style, field, value)
    return style


def resolve_image_backend(
    *, host: str = DEFAULT_HOST, checkpoint: str = DEFAULT_CHECKPOINT, **kwargs: Any
) -> tuple[ComfyUIBackend | None, str]:
    """Return a usable local image backend, or None plus why not.

    Callers fall back to the local placeholder renderer. A missing engine makes
    the pictures worse; it never stops the run.
    """
    backend = ComfyUIBackend(host=host, checkpoint=checkpoint, **kwargs)
    status = backend.availability()
    return (backend, status.reason) if status.ok else (None, status.reason)
