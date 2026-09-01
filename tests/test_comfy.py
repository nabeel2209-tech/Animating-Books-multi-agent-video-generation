"""The ComfyUI adapter, exercised against a stub that speaks ComfyUI's API.

Same reasoning as the Ollama tests: the contract is checkable without a 7 GB
checkpoint on disk, and the parts that break in practice -- a rejected workflow,
a graph that errors mid-run, a job that never finishes -- are all reachable.
"""

import io
import json
import struct
import threading
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from bookreel.bible.models import StyleLock
from bookreel.providers.base import ImageRequest, TextToImage
from bookreel.providers.comfy import (
    ComfyError, ComfyUIBackend, build_workflow, resolve_image_backend,
)

STYLE = StyleLock(width=512, height=288, steps=20, cfg=5.0, sampler="dpmpp_2m_sde")


def _png(width=8, height=8):
    """A real one-pixel-ish PNG, so downloads can be checked byte for byte."""
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


class _State:
    def __init__(self):
        self.checkpoints = ["sd_xl_base_1.0.safetensors"]
        self.submitted = []
        self.uploads = []
        self.reject = False
        self.error = False
        self.never_finishes = False
        self.image = _png()


@pytest.fixture
def stub():
    state = _State()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, payload, content_type="application/json"):
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/system_stats"):
                return self._send({"system": {"os": "posix"}})
            if self.path.startswith("/object_info/CheckpointLoaderSimple"):
                return self._send({"CheckpointLoaderSimple": {"input": {"required": {
                    "ckpt_name": [state.checkpoints]}}}})
            if self.path.startswith("/history/"):
                if state.never_finishes:
                    return self._send({})
                prompt_id = self.path.rsplit("/", 1)[1]
                if state.error:
                    return self._send({prompt_id: {
                        "status": {"status_str": "error", "messages": ["bad node"]}}})
                return self._send({prompt_id: {"outputs": {"save": {"images": [
                    {"filename": "bookreel_0001.png", "subfolder": "", "type": "output"}]}}}})
            if self.path.startswith("/view"):
                return self._send(state.image, "image/png")
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length)
            if self.path.startswith("/upload/image"):
                state.uploads.append(raw)
                return self._send({"name": "prev.png", "subfolder": "", "type": "input"})
            state.submitted.append(json.loads(raw))
            if state.reject:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error": "prompt outputs failed validation"}')
                return
            self._send({"prompt_id": "abc123", "number": 1})

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.host = f"http://127.0.0.1:{server.server_port}"
    yield state
    server.shutdown()
    server.server_close()


def _backend(stub, **kwargs):
    kwargs.setdefault("timeout", 5)
    kwargs.setdefault("poll_interval", 0.01)
    return ComfyUIBackend(host=stub.host, checkpoint="sd_xl_base_1.0.safetensors", **kwargs)


class TestWorkflow:
    """The graph uses core nodes only, so it runs on a stock install."""

    CORE_NODES = {
        "CheckpointLoaderSimple", "CLIPTextEncode", "KSampler", "VAEDecode",
        "SaveImage", "EmptyLatentImage", "LoadImage", "VAEEncode", "ImageScale",
    }

    def test_only_core_nodes_are_used(self):
        for request in (
            ImageRequest(prompt="x", style=STYLE, seed=1),
            ImageRequest(prompt="x", style=STYLE, seed=1, init_image="/tmp/a.png"),
        ):
            graph = build_workflow(request, checkpoint="c.safetensors", init_image="a.png")
            used = {node["class_type"] for node in graph.values()}
            assert used <= self.CORE_NODES, f"needs a custom node pack: {used - self.CORE_NODES}"

    def test_the_style_lock_drives_the_sampler(self):
        graph = build_workflow(
            ImageRequest(prompt="x", style=STYLE, seed=42), checkpoint="c.safetensors"
        )
        inputs = graph["sampler"]["inputs"]
        assert inputs["steps"] == STYLE.steps
        assert inputs["cfg"] == STYLE.cfg
        assert inputs["sampler_name"] == STYLE.sampler
        assert inputs["seed"] == 42

    def test_the_negative_prompt_is_the_locked_one(self):
        graph = build_workflow(
            ImageRequest(prompt="x", style=STYLE, seed=1), checkpoint="c.safetensors"
        )
        assert graph["negative"]["inputs"]["text"] == STYLE.negative_prompt

    def test_the_look_is_appended_not_written_per_shot(self):
        graph = build_workflow(
            ImageRequest(prompt="MCU Elena", style=STYLE, seed=1), checkpoint="c.safetensors"
        )
        text = graph["positive"]["inputs"]["text"]
        assert text.startswith("MCU Elena")
        assert STYLE.look in text

    def test_txt2img_starts_from_an_empty_latent(self):
        graph = build_workflow(
            ImageRequest(prompt="x", style=STYLE, seed=1), checkpoint="c.safetensors"
        )
        assert graph["latent"]["class_type"] == "EmptyLatentImage"
        assert graph["sampler"]["inputs"]["denoise"] == 1.0

    def test_a_continuity_chain_becomes_img2img(self):
        graph = build_workflow(
            ImageRequest(prompt="x", style=STYLE, seed=1,
                         init_image="/tmp/prev.png", init_denoise=0.35),
            checkpoint="c.safetensors", init_image="prev.png",
        )
        assert graph["latent"]["class_type"] == "VAEEncode"
        assert graph["sampler"]["inputs"]["denoise"] == 0.35
        assert graph["load_init"]["inputs"]["image"] == "prev.png"

    def test_an_init_image_is_resized_to_the_locked_format(self):
        graph = build_workflow(
            ImageRequest(prompt="x", style=STYLE, seed=1, init_image="/tmp/p.png"),
            checkpoint="c.safetensors", init_image="p.png",
        )
        assert graph["resize_init"]["inputs"]["width"] == STYLE.width
        assert graph["resize_init"]["inputs"]["height"] == STYLE.height


class TestAvailability:
    def test_ready_when_the_checkpoint_is_present(self, stub):
        assert _backend(stub).availability().ok

    def test_a_missing_checkpoint_lists_what_is_there(self, stub):
        stub.checkpoints = ["dreamshaper.safetensors"]
        status = _backend(stub).availability()
        assert not status.ok and "dreamshaper" in status.reason

    def test_an_unreachable_server_says_how_to_start_it(self):
        status = ComfyUIBackend(host="http://127.0.0.1:59998", timeout=2).availability()
        assert not status.ok and "python main.py" in status.reason

    def test_resolve_returns_none_and_a_reason(self):
        backend, reason = resolve_image_backend(host="http://127.0.0.1:59998", timeout=2)
        assert backend is None and "no ComfyUI" in reason


class TestGeneration:
    def test_it_satisfies_the_text_to_image_protocol(self, stub):
        assert isinstance(_backend(stub), TextToImage)

    def test_an_image_is_written_to_the_requested_path(self, stub, tmp_path):
        out = tmp_path / "shot.png"
        result = _backend(stub).generate(
            ImageRequest(prompt="MCU Elena", style=STYLE, seed=3), out
        )
        assert out.read_bytes() == stub.image
        assert result.seed == 3
        assert result.meta["backend"] == "comfyui"

    def test_the_submitted_graph_carries_the_prompt(self, stub, tmp_path):
        _backend(stub).generate(
            ImageRequest(prompt="WS the harbour", style=STYLE, seed=1), tmp_path / "a.png"
        )
        graph = stub.submitted[0]["prompt"]
        assert "WS the harbour" in graph["positive"]["inputs"]["text"]

    def test_an_init_image_is_uploaded_first(self, stub, tmp_path):
        previous = tmp_path / "prev.png"
        previous.write_bytes(stub.image)
        _backend(stub).generate(
            ImageRequest(prompt="x", style=STYLE, seed=1, init_image=str(previous)),
            tmp_path / "next.png",
        )
        assert stub.uploads, "img2img needs the frame on the server first"
        assert stub.submitted[0]["prompt"]["latent"]["class_type"] == "VAEEncode"

    def test_generation_is_counted(self, stub, tmp_path):
        backend = _backend(stub)
        for index in range(3):
            backend.generate(
                ImageRequest(prompt="x", style=STYLE, seed=index), tmp_path / f"{index}.png"
            )
        assert backend.generated == 3


class TestFailureModes:
    def test_a_rejected_workflow_is_an_explicit_error(self, stub, tmp_path):
        stub.reject = True
        with pytest.raises(ComfyError, match="HTTP 400"):
            _backend(stub).generate(
                ImageRequest(prompt="x", style=STYLE, seed=1), tmp_path / "a.png"
            )

    def test_a_graph_that_errors_mid_run_is_surfaced(self, stub, tmp_path):
        stub.error = True
        with pytest.raises(ComfyError, match="errored"):
            _backend(stub).generate(
                ImageRequest(prompt="x", style=STYLE, seed=1), tmp_path / "a.png"
            )

    def test_a_job_that_never_finishes_times_out(self, stub, tmp_path):
        stub.never_finishes = True
        with pytest.raises(ComfyError, match="did not finish"):
            _backend(stub, timeout=0.3).generate(
                ImageRequest(prompt="x", style=STYLE, seed=1), tmp_path / "a.png"
            )


class TestStyleLoRA:
    """A step-distilled LoRA is useless if the graph never loads it."""

    def test_no_lora_means_no_lora_node(self):
        graph = build_workflow(
            ImageRequest(prompt="x", style=STYLE, seed=1), checkpoint="c.safetensors"
        )
        assert "style_lora" not in graph
        assert graph["sampler"]["inputs"]["model"] == ["loader", 0]

    def test_a_style_lora_is_loaded_and_wired_through(self):
        from bookreel.providers.comfy import apply_preset

        style = apply_preset(StyleLock(width=512, height=288), "lightning")
        graph = build_workflow(
            ImageRequest(prompt="x", style=style, seed=1), checkpoint="c.safetensors"
        )
        assert graph["style_lora"]["class_type"] == "LoraLoader"
        assert graph["style_lora"]["inputs"]["lora_name"].endswith(".safetensors")
        # Both the sampler and the text encoders must read through the LoRA.
        assert graph["sampler"]["inputs"]["model"] == ["style_lora", 0]
        assert graph["positive"]["inputs"]["clip"] == ["style_lora", 1]
        assert graph["negative"]["inputs"]["clip"] == ["style_lora", 1]

    def test_the_lora_node_is_still_a_core_node(self):
        from bookreel.providers.comfy import apply_preset

        style = apply_preset(StyleLock(width=512, height=288), "lightning")
        graph = build_workflow(
            ImageRequest(prompt="x", style=style, seed=1), checkpoint="c.safetensors"
        )
        assert graph["style_lora"]["class_type"] in TestWorkflow.CORE_NODES | {"LoraLoader"}


class TestPresets:
    def test_lightning_sets_the_settings_it_needs(self):
        from bookreel.providers.comfy import apply_preset

        style = apply_preset(StyleLock(), "lightning")
        assert style.steps == 4
        assert style.cfg == 1.0, "guidance must be off for a distilled LoRA"
        assert style.sampler == "euler"
        assert style.scheduler == "sgm_uniform"
        assert style.lora_path

    def test_sdxl_clears_the_lora_again(self):
        from bookreel.providers.comfy import apply_preset

        style = apply_preset(apply_preset(StyleLock(), "lightning"), "sdxl")
        assert style.lora_path is None
        assert style.cfg == 5.5 and style.steps == 30

    def test_the_scheduler_comes_from_the_lock(self):
        from bookreel.providers.comfy import apply_preset

        style = apply_preset(StyleLock(width=512, height=288), "lightning")
        graph = build_workflow(
            ImageRequest(prompt="x", style=style, seed=1), checkpoint="c.safetensors"
        )
        assert graph["sampler"]["inputs"]["scheduler"] == "sgm_uniform"

    def test_an_unknown_preset_is_refused(self):
        from bookreel.providers.comfy import apply_preset

        with pytest.raises(KeyError, match="unknown preset"):
            apply_preset(StyleLock(), "turbo9000")


class TestIdentityConditioning:
    """The one place this file leaves core ComfyUI, and why."""

    def _graph(self, weight=0.8):
        from bookreel.providers.comfy import DEFAULT_CLIP_VISION, DEFAULT_IPADAPTER
        from bookreel.providers.base import IdentityRef

        return build_workflow(
            ImageRequest(
                prompt="MCU Elena", style=STYLE, seed=1,
                identities=[IdentityRef(character_id="elena",
                                        reference_image="/tmp/ref.png",
                                        adapter_weight=weight)],
            ),
            checkpoint="c.safetensors", reference_image="ref.png",
            ipadapter=DEFAULT_IPADAPTER, clip_vision=DEFAULT_CLIP_VISION,
        )

    def test_the_adapter_sits_between_the_lora_and_the_sampler(self):
        graph = self._graph()
        assert graph["sampler"]["inputs"]["model"] == ["ipa", 0]
        assert graph["ipa"]["inputs"]["model"] == ["loader", 0]

    def test_it_conditions_on_the_reference_face(self):
        graph = self._graph()
        assert graph["ipa_reference"]["inputs"]["image"] == "ref.png"
        assert graph["ipa"]["inputs"]["image"] == ["ipa_reference", 0]

    def test_the_measured_settings_are_the_ones_used(self):
        """'style and composition' transfers the look, not the person."""
        inputs = self._graph()["ipa"]["inputs"]
        assert inputs["weight_type"] == "linear"
        assert inputs["embeds_scaling"] == "K+V"

    def test_the_adapter_weight_comes_from_the_character(self):
        assert self._graph(weight=1.0)["ipa"]["inputs"]["weight"] == 1.0

    def test_no_reference_means_no_adapter_and_core_nodes_only(self):
        graph = build_workflow(
            ImageRequest(prompt="x", style=STYLE, seed=1), checkpoint="c.safetensors"
        )
        assert "ipa" not in graph
        used = {node["class_type"] for node in graph.values()}
        assert used <= TestWorkflow.CORE_NODES

    def test_a_backend_without_the_models_does_not_pretend(self):
        from bookreel.providers.comfy import ComfyUIBackend, has_identity_conditioning

        assert has_identity_conditioning(ComfyUIBackend())
        assert not has_identity_conditioning(
            ComfyUIBackend(ipadapter=None, clip_vision=None)
        )


class TestSDXLBuckets:
    """Off-bucket sizes make SDXL repeat the subject; that must not be silent."""

    def test_a_trained_size_passes(self):
        from bookreel.providers.comfy import check_bucket

        assert check_bucket(1344, 768) is None
        assert check_bucket(1024, 1024) is None

    def test_an_off_bucket_size_warns_and_names_the_nearest(self):
        from bookreel.providers.comfy import check_bucket

        warning = check_bucket(1024, 576)
        assert warning and "1344x768" in warning
        assert "duplicate" in warning

    def test_the_nearest_bucket_matches_aspect(self):
        from bookreel.providers.comfy import nearest_bucket

        assert nearest_bucket(1920, 1080) == (1344, 768)
        assert nearest_bucket(1000, 1000) == (1024, 1024)

    def test_the_style_default_is_already_a_bucket(self):
        from bookreel.bible.models import StyleLock
        from bookreel.providers.comfy import check_bucket

        style = StyleLock()
        assert check_bucket(style.width, style.height) is None
