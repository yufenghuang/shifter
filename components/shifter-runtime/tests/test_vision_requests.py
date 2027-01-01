"""Images from the request to the target's prefill, without a GPU: preprocessing, prompt cells, positions, cache keys, HTTP."""
import base64
import io
import json
import threading
import urllib.error

import numpy as np
import pytest

from shifter.configuration import ServerSettings
from shifter.processing.images import ImageGeometry, decode_image, fit_size, image_bytes, patch_image
from shifter.recipes.prepared import SharedPreparedRecipe
from shifter.recipes.shifter.qwen4_moe import vision as qwen4
from shifter.recipes.vision import RequestCancelled, VisionService
from shifter.runtime import ContinuousBatchScheduler, InferenceService, ModelDeployment
from shifter.runtime.state import PrefixIdentity, PrefixIndex
from shifter.server import running_server
import test_http_serving as serving
import test_scheduler as scheduling

Image = pytest.importorskip("PIL.Image")
WIDTH = 8
GEOMETRY = ImageGeometry(min_pixels=4096, max_pixels=1 << 20)


def png(color=(200, 30, 30), size=(64, 96)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class Encoder:
    bytes, device_seconds = 1000, 0.001

    def __init__(self):
        self.images, self.closed, self.fail = [], False, False

    def encode(self, image):
        self.images.append(image)
        if self.fail:
            raise RuntimeError("device lost")
        return np.full((image.rows, WIDTH), len(self.images), np.uint16)

    def close(self):
        self.closed = True


def service(encoders=None, **options):
    opened = encoders if encoders is not None else []

    def open_encoder():
        opened.append(Encoder())
        return opened[-1]

    from shifter.recipes.vision import VisionRecipe
    return VisionService(VisionRecipe(GEOMETRY, qwen4.expand_prompt, qwen4.prompt_media), open_encoder, **options)


def reference_positions(tokens, grids, merge=2):
    """The model's own rule, cell by cell: text advances every axis by one, an image spans its merged grid."""
    result, following, cell, grids = [], 0, 0, iter(grids)
    while cell < len(tokens):
        if tokens[cell] != qwen4.PAD:
            result.append((following,) * 3)
            following, cell = following + 1, cell + 1
            continue
        high, wide = (side // merge for side in next(grids))
        result += [(following, following + r, following + c) for r in range(high) for c in range(wide)]
        following, cell = following + max(high, wide), cell + high * wide
    return np.asarray(result)


def test_patches_keep_every_pixel_in_merge_order():
    rgb = np.random.default_rng(1).integers(0, 256, (64, 96, 3), np.uint8)
    patches = patch_image(rgb, GEOMETRY)
    assert patches.grid == (4, 6) and patches.rows == 6
    index = 0
    for r in range(0, 4, 2):
        for c in range(0, 6, 2):
            for dr in range(2):
                for dc in range(2):
                    y, x = 16 * (r + dr), 16 * (c + dc)
                    assert np.array_equal(patches.pixels[index].reshape(3, 16, 16),
                                          rgb[y:y + 16, x:x + 16].transpose(2, 0, 1))
                    index += 1


@pytest.mark.parametrize("url,message", [
    ("https://example.com/a.png", "inline"), ("data:image/png;base64,@@", "base64"),
    ("data:image/png;base64," + base64.b64encode(b"not an image").decode(), ""),
    (png(size=(4000, 4)), "")])
def test_bad_images_are_refused_with_their_number(url, message):
    with pytest.raises(ValueError, match="image 2: .*" + message):
        service().read([png(), url])


def test_limits_hold_before_anything_is_encoded():
    vision = service()
    with pytest.raises(OverflowError):
        vision.read([png(size=(640, 640))] * 2, max_rows=500)
    high, wide = fit_size(3000, 5000, GEOMETRY.limited(256))
    assert high * wide <= 256 * 32 * 32 and high % 32 == wide % 32 == 0


def test_positions_follow_the_model_and_text_after_the_images_keeps_its_cell():
    vision = service()
    images = vision.read([png(size=(64, 160)), png((1, 2, 3), (224, 64)), png((9, 9, 9), (96, 96))])
    prompt = vision.expand([5, 6, qwen4.PAD, 7, qwen4.PAD, qwen4.PAD, 8, 9, 10, 11, 12], images)
    media = vision.encode(prompt)
    reference = reference_positions(prompt.tokens, [image.grid for image in images])
    assert np.array_equal(media.positions - media.shift, reference)     # a common shift is invisible to rotary attention
    last = media.spans[-1].end
    assert np.array_equal(media.positions[last:], np.repeat(np.arange(last, len(prompt.tokens))[:, None], 3, 1))
    assert not media.touches(last, len(prompt.tokens) + 5) and media.touches(0, 1) == (media.shift != 0)
    for chunk in (3, 7, 64):                                            # any chunking sees the same rows and positions
        rows = np.zeros((len(prompt.tokens), WIDTH), np.uint16)
        for first in range(0, len(rows), chunk):
            for offset, part in media.rows_in(first, min(first + chunk, len(rows))):
                rows[first + offset:first + offset + len(part)] = part
        assert [int(rows[span.start, 0]) for span in media.spans] == [1, 2, 3]
        assert np.count_nonzero(rows[:, 0]) == sum(image.rows for image in images)


def test_prompt_and_image_counts_must_agree_and_text_must_follow():
    vision = service()
    images = vision.read([png()])
    with pytest.raises(ValueError, match="1 image positions|0 image positions"):
        vision.expand([1, 2, 3], images)
    with pytest.raises(ValueError, match="video"):
        vision.expand([qwen4.VIDEO], ())
    with pytest.raises(ValueError, match="after its last image"):
        vision.encode(vision.expand([1, qwen4.PAD, 2, 3], images))


def test_equal_prompts_with_different_images_never_share_a_prefix():
    vision = service()
    prompts = [vision.expand([5, qwen4.PAD, 6, 7, 8, 9], vision.read([png(color)])) for color in ((1, 1, 1), (2, 2, 2), (1, 1, 1))]
    assert prompts[0].tokens == prompts[1].tokens
    first, second, again = (vision.encode(prompt) for prompt in prompts)
    keys = [media.cache_tokens(prompt.tokens) for media, prompt in zip((first, second, again), prompts)]
    assert keys[0] == keys[2] != keys[1]
    index, identity = PrefixIndex(4), PrefixIdentity("m", "e", "s", "fast", "1")
    from dataclasses import replace
    from shifter.runtime.state import CheckpointRef
    index.publish(replace(identity, input_identity=first.input_identity), keys[0], CheckpointRef(object(), len(keys[0]), 1), None)
    matched = lambda media, key: index.match(replace(identity, input_identity=media.input_identity), (*key, 1))[0]
    assert matched(again, keys[2]).position == len(keys[0])
    assert getattr(matched(second, keys[1]), "position", 0) == 0
    assert getattr(index.match(identity, (*prompts[0].tokens, 1))[0], "position", 0) == 0


def test_the_service_loads_late_keeps_rows_and_starts_over_after_a_failure():
    opened = []
    vision = service(opened)
    prompt = vision.expand([1, qwen4.PAD, 2, 3, 4, 5], vision.read([png()]))
    assert not opened and not vision.statistics()["loaded"]
    vision.encode(prompt)
    vision.encode(prompt)
    assert len(opened) == 1 and len(opened[0].images) == 1 and vision.statistics()["images_reused"] == 1
    opened[0].fail = True
    other = vision.expand([1, qwen4.PAD, 2, 3, 4, 5], vision.read([png((0, 0, 9))]))
    with pytest.raises(RuntimeError, match="device lost"):
        vision.encode(other)
    assert opened[0].closed and not vision.statistics()["loaded"]
    vision.encode(other)
    assert len(opened) == 2
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(RequestCancelled):
        vision.encode(other, cancel)
    vision.close()
    assert opened[1].closed
    with pytest.raises(RuntimeError, match="closed"):
        vision.encode(vision.expand([1, qwen4.PAD, 2, 3, 4, 5], vision.read([png((7, 7, 7))])))
    eager = []
    service(eager, eager=True).close()
    assert len(eager) == 1 and eager[0].closed
    assert len(eager[0].images) == 1        # a small one, which loads what the first request needs


class MediaResources(scheduling.Resources):
    def __init__(self, capacity=2, batch_size=512):
        super().__init__(capacity, batch_size)
        self.attached = []

    def attach_media(self, slot, media):
        assert slot in self.live
        self.attached.append((slot, media))


def test_the_scheduler_attaches_images_before_the_first_chunk_and_leaves_no_narrow_one():
    execution = scheduling.Execution()
    execution.resources = MediaResources()
    model = scheduling.deployment("demo", execution, max_batch_tokens=128, prefill_chunk_size=128)
    vision = service()
    prompt = vision.expand([1, qwen4.PAD, 2, 3, 4, 5], vision.read([png(size=(512, 512))]))
    media = vision.encode(prompt)
    tokens = [token % 60 for token in prompt.tokens]
    scheduler = ContinuousBatchScheduler([model])
    try:
        assert len(scheduling.collect(scheduler, scheduler.submit(model, tokens, scheduling.policy(2), None, media))) == 2
        assert execution.resources.attached == [(0, media)]
        widths = [len(batch.tokens) for batch in execution.batches if not isinstance(batch.tokens, int)][:-1]
        assert sum(widths) == len(tokens) and min(widths) >= 64
        text_only = scheduling.Execution()
        other = scheduling.deployment("text", text_only)
    finally:
        scheduler.close()
    scheduler = ContinuousBatchScheduler([other])
    try:                                                                # an engine without image support refuses, never ignores
        with pytest.raises(RuntimeError, match="does not read images"):
            scheduling.collect(scheduler, scheduler.submit(other, tokens, scheduling.policy(2), None, media))
        assert not text_only.batches
    finally:
        scheduler.close()


@pytest.fixture
def endpoint():
    execution = serving.Execution()
    attached = []
    execution.resources.attach_media = lambda slot, media: attached.append(media)
    execution.resources.context_size = execution.context_size = 128
    # The chat template's part: one pad token for an image, between text.
    execution.format_chat = lambda messages, options: " ".join(
        part["text"] if part["type"] == "text" else str(qwen4.PAD)
        for message in messages for part in ([{"type": "text", "text": message["content"]}]
                                             if isinstance(message["content"], str) else message["content"]))
    forward = execution.execute_batch
    execution.execute_batch = lambda batch, *, mode: forward(
        type(batch)(np.where(batch.tokens == qwen4.PAD, 0, batch.tokens), batch.positions, batch.sequences, batch.outputs), mode=mode)
    prepared = SharedPreparedRecipe(execution, {"fast": 3})
    vision = service()
    row = lambda name, vision: ModelDeployment(name, name, "fast", prepared.bind("fast"), 128, {}, frozenset(), "recipe", "demo",
                                               prepared.processor, vision=vision, text_only="" if vision else "no projector")
    runtime = InferenceService([row("seeing", vision), row("reading", None)], owners=[prepared])
    with running_server(runtime, ServerSettings(port=0, api_key="secret")) as http:
        yield f"http://127.0.0.1:{http.server_port}", attached, vision
    runtime.close()


def chat(url, content, model="seeing"):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": 2, "temperature": 0,
            "repeat_last_n": 0}                                       # the fake vocabulary has no pad token
    with serving.request(url, "/v1/chat/completions", body) as response:
        return json.load(response)


def part(url, **options):
    return {"type": "image_url", "image_url": {"url": url, **options}}


def test_a_chat_request_carries_its_images_in_order(endpoint):
    url, attached, vision = endpoint
    result = chat(url, [{"type": "text", "text": "1 2"}, part(png()), {"type": "text", "text": "3"},
                        part(png((0, 0, 255), (32, 128))), {"type": "text", "text": "4 5 6 7"}])
    media, = attached
    assert [span.start for span in media.spans] == [2, 2 + 6 + 1]
    assert result["usage"]["prompt_tokens"] == 7 + sum(len(span.rows) for span in media.spans)
    assert result["choices"][0]["message"]["content"] == "8,9,"
    chat(url, "1 2 3")
    assert len(attached) == 1                                           # text requests carry none


@pytest.mark.parametrize("content,model,text", [
    ([part("http://example.com/x.png"), {"type": "text", "text": "1 2 3 4"}], "seeing", "inline"),
    ([part(png()), {"type": "text", "text": "1 2 3 4"}], "reading", "text only: no projector"),
    ([part(png(), detail="low"), {"type": "text", "text": "1 2 3 4"}], "seeing", "detail"),
    ([{"type": "input_audio"}], "seeing", "content parts"),
    ([part(png(size=(960, 960))), {"type": "text", "text": "1 2 3 4"}], "seeing", "context")])
def test_requests_that_cannot_be_served_are_refused(endpoint, content, model, text):
    url, attached, _ = endpoint
    with pytest.raises(urllib.error.HTTPError) as caught:
        chat(url, content, model)
    assert 400 <= caught.value.code < 500 and text in caught.value.read().decode()
    assert not attached


def test_an_image_file_is_upright_and_opaque():
    buffer = io.BytesIO()
    picture = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
    picture.save(buffer, "PNG")
    assert decode_image(buffer.getvalue()).min() == 255
    buffer = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (64, 32)).save(buffer, "JPEG", exif=exif)
    assert decode_image(buffer.getvalue()).shape == (64, 32, 3)
    assert image_bytes(png()).startswith(b"\x89PNG")


@pytest.mark.parametrize("host_first, stage, reads", [
    (None, None, True), (0, None, True), (None, (0, 20), True), (7, None, False), (None, (20, 40), False)])
def test_every_engine_that_starts_the_model_places_the_image_rows(host_first, stage, reads):
    """The Intel engine marks a whole model with first layer 0, the AMD engine with None; only a later stage takes rows as they come."""
    from types import SimpleNamespace

    from shifter.recipes.shifter.qwen4_moe.sycl_engine import SharedSyclProgram

    assert SharedSyclProgram._reads_tokens(SimpleNamespace(_host_stage_first=host_first, _stage=stage)) is reads


def test_placements_go_from_the_default_arithmetic_to_the_smallest(monkeypatch):
    from types import SimpleNamespace
    from shifter.recipes import vision

    sizes = {"bf16": 1500, "int8": 700, "packed": 500, "wide": 900}
    monkeypatch.setattr(vision, "import_module", lambda name: SimpleNamespace(
        precisions=lambda codec: tuple(sizes), required_bytes=lambda shape, patches, precision, view: sizes[precision]))
    monkeypatch.setattr(vision, "CompanionWeights", lambda path: SimpleNamespace(codec="SQ4"))
    card = SimpleNamespace(vendor="nvidia", name="card", view=lambda api: object())
    inventory = SimpleNamespace(resolve=lambda uuid: card)
    tower = SimpleNamespace(shape=None, patches=16)

    def placed(**settings):
        rows = vision.vision_placements({"projector": "p", **settings}, tower, inventory, "gpu")
        return [(row.precision, row.bytes - vision.OVERHEAD) for row in rows]

    assert placed() == placed(precision="auto") == [("bf16", 1500), ("int8", 700), ("packed", 500)]     # one that needs more never follows
    assert placed(precision="int8") == [("int8", 700)]
    with pytest.raises(ValueError, match="bf16 or int8 or packed"):
        placed(precision="int4")

    def loads(**settings):
        return {row.eager for row in vision.vision_placements({"projector": "p", **settings}, tower, inventory, "gpu")}

    assert loads() == loads(residency="resident") == loads(residency="elastic", load="eager") == {True}
    assert loads(residency="elastic") == loads(load="lazy") == {False}


def test_a_quantized_projector_stores_every_matrix_and_pads_ffn_down():
    from shifter.recipes.shifter.qwen4_moe.vision import SHAPE

    assert all(SHAPE.quantizes(name) for name in ("v.blk.0.attn_qkv", "v.blk.3.ffn_down", "mm.0"))
    assert (SHAPE.padded, SHAPE.columns("v.blk.3.ffn_down.weight"), SHAPE.columns("v.blk.3.ffn_up.weight")) == (4352, 4304, None)


def test_a_padded_matrix_decodes_to_its_own_columns():
    from shifter.weights.companion_banks import Bank, SQ8
    from shifter.weights.gguf import Tensor
    from shifter.weights.ggml_codecs import bf16_values
    from shifter.weights.hadamard import inverse_signed_hadamard

    random = np.random.default_rng(1)
    codes, signs = random.integers(-127, 128, (3, 256)).astype(np.int8), random.choice([-1, 1], 256).astype(np.int8)
    data = np.frombuffer(codes.tobytes() + np.array([0x3F80] * 3, "<u2").tobytes() + signs.tobytes(), np.uint8)
    bank = Bank(SQ8, (3, 256), 128, {"q": Tensor((768,), 24, 0, 768), "co": Tensor((6,), 24, 768, 6), "signs": Tensor((256,), 24, 774, 256)})
    whole = inverse_signed_hadamard(codes.astype(np.float32), signs, 128)
    got = bf16_values(bank.bf16(data, 250)).reshape(3, 250)
    np.testing.assert_allclose(got, whole[:, :250], atol=np.abs(whole).max() / 128)
    assert bank.bf16(data).size == 3 * 256


UUID = "0" * 31 + "1"


def elastic(opened, idle=30):
    from shifter.runtime.ondemand import OnDemandGrant

    return service(opened, grant=OnDemandGrant("vision encoder", 1000), idle_timeout=idle, uuids=[UUID])


class Cache:
    """A model's caches on the encoder's GPU."""

    account = None

    def __init__(self):
        self.owes, self.log = 0, []

    def borrow(self, lender, size):
        self.owes = size
        self.log.append(threading.current_thread().name)
        return size

    def repay(self, lender):
        self.owes = 0
        self.log.append(threading.current_thread().name)
        return 0


def test_an_idle_engine_and_a_busy_one_return_the_encoders_memory(endpoint):
    """Through the real service: only the models' thread touches the caches, and rows outlive the encoder."""
    from types import SimpleNamespace

    url, attached, vision = endpoint
    opened, caches = [], Cache()
    other = elastic(opened)
    vision.encode, vision.read, vision.expand = other.encode, other.read, other.expand
    execution = SimpleNamespace(loan_caches=lambda: [(UUID, caches, ""), ("0" * 31 + "2", Cache(), ""), (UUID, None, "its experts stay")])
    scheduler = next(value for value in map(lambda t: getattr(getattr(t, "_target", None), "__self__", None), threading.enumerate())
                     if isinstance(value, ContinuousBatchScheduler))
    other.connect([SimpleNamespace(execution=execution, grants=None)], scheduler.between_steps)
    scheduler.between_steps(lambda: None).result(5)
    assert caches.owes == 1000 and other.statistics()["grant"]["limits"] == ["its experts stay"]
    picture = [part(png()), {"type": "text", "text": "1 2 3 4"}]
    first = chat(url, picture)["choices"][0]["message"]["content"]
    assert caches.owes == 0 and len(opened) == 1
    other._tower.idle_timeout = 0
    other._tower._idle_from_now()
    for _ in range(500):
        if caches.owes:
            break
        threading.Event().wait(.01)
    assert opened[0].closed and caches.owes == 1000
    assert chat(url, picture)["choices"][0]["message"]["content"] == first
    assert len(opened) == 1 and caches.owes == 1000 and other.statistics()["images_reused"] == 1
    other._tower.idle_timeout = 30
    new = [part(png((0, 9, 0))), {"type": "text", "text": "1 2 3 4"}]
    chat(url, new)
    # Its destruction fails: new images are refused, while text and known images are served.
    works, opened[1].close = opened[1].close, lambda: 1 / 0
    with pytest.raises(ZeroDivisionError):
        other._tower._shut()
    with pytest.raises(urllib.error.HTTPError):
        chat(url, [part(png((0, 0, 9))), {"type": "text", "text": "1 2 3 4"}])
    assert chat(url, picture)["choices"][0]["message"]["content"] == first and chat(url, "1 2 3")
    assert len(opened) == 2 and caches.owes == 0
    opened[1].close = works
    chat(url, [part(png((0, 0, 9))), {"type": "text", "text": "1 2 3 4"}])
    assert len(opened) == 3 and len(set(caches.log)) == 1 and caches.log[0] != threading.current_thread().name
    other.close()


def test_all_images_of_a_prompt_share_one_encoder():
    opened = []
    vision = elastic(opened, 0)
    vision._tower.connect([], None)
    images = vision.read([png((shade, 0, 0)) for shade in (1, 2, 3)])
    vision.encode(vision.expand([1, qwen4.PAD, 2, qwen4.PAD, 3, qwen4.PAD, 4, 5, 6, 7], images))
    assert len(opened) == 1 and len(opened[0].images) == 3
    vision.close()
    assert opened[0].closed


def test_residency_settings_are_checked_exported_and_replayed(tmp_path):
    from shifter.cli import replayable_profile
    from shifter.configuration import Profile

    make = lambda vision: Profile.model_validate({"model": str(model), "vision": vision})  # noqa: E731
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    for wrong in ({"residency": "sometimes"}, {"residency": "elastic", "idle_timeout": -1}, {"idle_timeout": 5},
                  {"residency": "resident", "idle_timeout": 5}, {"residency": "elastic", "idle_timeout": True},
                  {"residency": "elastic", "idle_timeout": float("inf")}):
        with pytest.raises(ValueError):
            make(wrong)
    settings = {"residency": "elastic", "idle_timeout": 0}
    record = [{"id": "m", "pquant": {"placement": {"companions": {"files": {"projector": {"path": "/p.gguf", "identity": "x"}}}}}}]
    export = replayable_profile(make(settings), record)
    assert export["vision"] == {**settings, "projector": "/p.gguf"}
    assert make(export["vision"]).vision == export["vision"]


# ---- a request with images from its acceptance to its end (Review 013, R12) --------------------------------------------------

class Lifecycle:
    """A service whose encoder and model wait for the test."""

    def __init__(self, limit=None):
        self.opened, self.log, self.closed = [], [], []
        self.encoding, self.go = threading.Event(), threading.Event()
        self.vision = service(self.opened)
        encode = self.vision._tower._open

        def opened():
            encoder = encode()
            work, close = encoder.encode, encoder.close

            def slow(image):
                self.encoding.set()
                assert self.go.wait(10)
                assert not encoder.closed
                return work(image)

            def closing():
                self.closed.append("encoder")
                close()
            encoder.encode, encoder.close = slow, closing
            return encoder
        self.vision._tower._open = opened
        self.execution = serving.Execution()
        self.execution.resources.attach_media = lambda slot, media: self.log.append(media)
        self.execution.resources.context_size = self.execution.context_size = 128
        self.execution.format_chat = lambda messages, options: f"{qwen4.PAD} 1 2 3 4"
        forward = self.execution.execute_batch
        self.stepping, self.step = threading.Event(), threading.Event()
        self.step.set()

        def run(batch, *, mode):
            self.stepping.set()
            assert self.step.wait(10)
            return forward(type(batch)(np.where(batch.tokens == qwen4.PAD, 0, batch.tokens), batch.positions, batch.sequences, batch.outputs), mode=mode)
        self.execution.execute_batch = run
        prepared = SharedPreparedRecipe(self.execution, {"fast": 3})
        self.service = InferenceService([ModelDeployment("m", "m", "fast", prepared.bind("fast"), 128, {}, frozenset(), "recipe", "demo",
                                                         prepared.processor, vision=self.vision)], owners=[prepared])
        if limit is not None:
            self.service.image_memory.limit = limit

    def ask(self, color=(1, 2, 3), cancel=None, on_text=None):
        """What the HTTP handler does. The answer, or the error's class."""
        body = {"max_tokens": 4, "temperature": 0, "repeat_last_n": 0}
        try:
            with self.service.accept("m", cancel) as accepted:
                prepared = self.service.prepare_request("m", "", body, chat=True, messages=[], images=[png(color)], accepted=accepted)
                return self.service.complete("m", "", body, chat=True, prepared=prepared, cancel=cancel, on_text=on_text,
                                             accepted=accepted).finish_reason
        except Exception as error:
            return type(error)

    def start(self, *args, **options):
        result = []
        thread = threading.Thread(target=lambda: result.append(self.ask(*args, **options)))
        thread.start()

        def answer():
            thread.join(10)
            assert not thread.is_alive()
            return result[0]
        return answer

    def closing(self):
        thread = threading.Thread(target=self.service.close)
        thread.start()
        return thread


def soon(holds):
    for _ in range(1000):
        if holds():
            return
        threading.Event().wait(.005)
    raise AssertionError("it never happened")


ONE = 6 * 3 * 32 * 32           # the pixels of one test image; its rows count nothing in the test recipe


def test_a_shutdown_waits_for_images_that_are_still_being_encoded():
    life = Lifecycle()
    answer = life.start()
    assert life.encoding.wait(5)
    assert life.service.statistics()["server"]["queued_requests"] == 1 and not life.service.drained()
    thread = life.closing()
    soon(lambda: life.service.status == "draining")
    assert life.ask() is RuntimeError                                   # nobody new
    thread.join(.1)
    assert thread.is_alive() and not life.closed and not life.execution.closed
    life.go.set()
    assert answer() == "length"                                         # the accepted one is served to its end
    thread.join(10)
    assert not thread.is_alive() and life.closed == ["encoder"] and life.execution.closed
    assert life.service.server.succeeded_requests_total == 1 and life.service.image_memory.held == 0


def test_a_shutdown_that_cancels_reaches_requests_that_are_being_prepared():
    life = Lifecycle()
    encoding, waiting = life.start((1, 1, 1)), None
    assert life.encoding.wait(5)
    waiting = life.start((2, 2, 2))
    soon(lambda: life.service.server.queued_requests == 2)
    life.service.begin_draining(cancel_pending=True)
    assert waiting() is RequestCancelled                                # at once, although the encoder is still busy
    assert not life.service.drained()
    life.go.set()
    assert encoding() in (RequestCancelled, "cancelled")
    assert life.service.drained() and life.service.server.cancelled_requests_total == 2 and life.service.image_memory.held == 0
    life.service.close()


def test_images_wait_for_memory_before_they_are_decoded(monkeypatch):
    from shifter.recipes import vision as module
    decoded, decode = [], module.decode_image
    monkeypatch.setattr(module, "decode_image", lambda data: decoded.append(1) or decode(data))
    life = Lifecycle(limit=2 * ONE)
    gone = threading.Event()
    answers = [life.start((shade, 0, 0)) for shade in (1, 2)]
    assert life.encoding.wait(5)
    soon(lambda: len(decoded) == 2)
    third = life.start((3, 0, 0), cancel=gone)
    soon(lambda: life.service.image_memory.record()["waiting"] == 1)
    fourth = life.start((4, 0, 0))
    soon(lambda: life.service.image_memory.record()["waiting"] == 2)
    assert len(decoded) == 2 and life.service.image_memory.held == 2 * ONE
    gone.set()
    assert third() is RequestCancelled                                  # it leaves the line, the next one moves up
    life.go.set()
    assert [answer() for answer in (*answers, fourth)] == ["length"] * 3
    record = life.service.image_memory.record()
    assert record["peak_bytes"] == 2 * ONE and record["held_bytes"] == record["waiting"] == 0 and len(decoded) == 3
    life.service.close()


@pytest.mark.parametrize("released", [True, False])
def test_rows_stay_charged_until_no_step_can_read_them(released):
    """A streaming client is gone at the first token, while the next step runs. Its handler has ended, but the images are charged until the slot
    is back, and for good if it never comes back."""
    life = Lifecycle()
    life.go.set()

    def first_text(_text):
        assert decoding.wait(5)
        raise ConnectionResetError
    decoding, run = threading.Event(), life.execution.execute_batch

    def second_waits(batch, *, mode):
        if batch.positions[0] >= 10:            # behind the prompt: six rows and four tokens
            life.step.clear()
            decoding.set()
        return run(batch, mode=mode)
    life.execution.execute_batch = second_waits
    answer = life.start(on_text=first_text)
    assert answer() is ConnectionResetError
    memory = life.service.image_memory
    held = 2 * life.log[0].spans[0].rows.nbytes
    assert life.service.drained() and not life.service.scheduler.idle() and memory.held == held
    if not released:
        life.execution.resources.release = lambda slots: 1 / 0
    life.step.set()
    soon(lambda: not memory.held)
    assert memory.stranded == (0 if released else held)
    (life.service if released else life.service.scheduler).close()


def test_an_encoder_that_never_returns_is_reported(monkeypatch):
    from shifter.runtime import service as module
    from shifter.runtime.scheduler import SchedulerStalled
    life = Lifecycle()
    answer = life.start()
    assert life.encoding.wait(5) and life.service.status == "ok"
    monkeypatch.setattr(module, "STALL_SECONDS", .05)
    soon(lambda: life.service.status == "unavailable")
    with pytest.raises(SchedulerStalled, match="vision encoder"):
        life.service.close()
    assert not life.closed and not life.execution.closed
    life.go.set()
    assert answer() == "length"
    life.service.close()


def test_a_dead_scheduler_ends_those_who_wait_for_image_memory(monkeypatch):
    from shifter.runtime.scheduler import SchedulerUnavailable
    life = Lifecycle(limit=ONE)
    first = life.start((1, 0, 0))
    assert life.encoding.wait(5)
    second = life.start((2, 0, 0))
    soon(lambda: life.service.image_memory.record()["waiting"] == 1)
    monkeypatch.setattr(life.service.scheduler, "_reap_cancellations", lambda: 1 / 0)
    assert second() is SchedulerUnavailable
    life.go.set()
    assert first() is SchedulerUnavailable


def test_an_allowance_serves_in_order_and_never_waits_for_itself():
    from shifter.runtime.allowance import Allowance
    from shifter.runtime.memory import MemoryLimitError
    bodies = Allowance("bodies", 10)
    big = bodies.take(50)                                               # alone it may need more than all of them share
    order, threads = [], []
    for name, size in (("a", 8), ("b", 8), ("c", 1)):
        threads.append(threading.Thread(target=lambda name=name, size=size: order.append((name, bodies.take(size)))))
        threads[-1].start()
        soon(lambda count=len(threads): bodies.record()["waiting"] == count)
    assert not order
    big.release(); big.release()                                        # once
    soon(lambda: len(order) == 1)
    assert order[0][0] == "a" and bodies.held == 8                      # "c" would fit but came later
    order[0][1].shrink(1)
    soon(lambda: len(order) == 3)
    assert [name for name, _ in order] == ["a", "b", "c"] and bodies.held == 10 == bodies.limit
    for _, share in order:
        share.release()
    assert bodies.held == 0
    bodies.take(9).strand()
    with pytest.raises(MemoryLimitError):
        bodies.take(2)
    bodies.take(1).release()
