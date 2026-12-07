"""Frozen SenseNova correction contract against actual Bridge execution wiring.

The native factory's Python wrapper is executed, but tensors/inference and HTTP
are mocked. Synthetic artifact bytes use real Pillow, not GPU generation.
"""

import ast
import __future__
import copy
import hashlib
import io
import json
import os
import re
import types
from contextlib import nullcontext
from pathlib import Path

import pytest
from PIL import Image

from test_job_progress_coalescing import progress
from test_sensenova_u16 import bridge, model_capability, native_prompt_parser
from test_sensenova_self_correction_draft_fixtures import (
    BOUNDARIES, COMPLETIONS, DISCOVERY, JOBS, PROGRESS, REJECTIONS, REVIEWS, set_path,
)
from sensenova_self_correction_draft import (
    CONTRACT, SELF_FIELDS, completion_error, materialize_bytes, nested_object, review_fields, sized_object, wire_bytes,
)


class Tensor:
    def __init__(self, shape):
        self.shape = tuple(shape)

    def clamp_(self, *args):
        return self

    def to(self, *args):
        return self

    def float(self):
        return self

    def transpose(self, first, second):
        shape = list(self.shape)
        shape[first], shape[second] = shape[second], shape[first]
        return Tensor(shape)


class UnknownSequence:
    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]


def factory_method():
    root = Path(os.environ.get("WAN2GP_ROOT", Path(__file__).resolve().parents[3]))
    path = root / "models/sensenova_u1/sensenova_u1_main.py"
    if not path.is_file():
        pytest.skip("Set WAN2GP_ROOT to execute the native SenseNova factory wrapper")
    tree = ast.parse(path.read_text())
    factory = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "model_factory")
    generate = next(node for node in factory.body if isinstance(node, ast.FunctionDef) and node.name == "generate")
    generate.decorator_list = []
    def cat(values):
        return Tensor((sum(value.shape[0] for value in values), *values[0].shape[1:]))
    torch = types.SimpleNamespace(cat=cat, nn=types.SimpleNamespace(functional=types.SimpleNamespace(
        interpolate=lambda image, size, **kwargs: Tensor((*image.shape[:-2], *size)))))
    namespace = {"torch": torch, "_MAX_IMAGES": 4, "_as_pil": lambda image: image,
                 "text_encoding_prompts": lambda *args: nullcontext(), "tqdm": types.SimpleNamespace(write=lambda *args: None)}
    exec(compile(ast.Module(body=[generate], type_ignores=[]), str(path), "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace["generate"], namespace


def native_custom_settings():
    root = Path(os.environ.get("WAN2GP_ROOT", Path(__file__).resolve().parents[3]))
    tree = ast.parse((root / "wgp.py").read_text())
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    names = {"collect_custom_settings_from_inputs"}
    while True:
        dependencies = {node.id for name in names for node in ast.walk(functions[name])
                        if isinstance(node, ast.Name) and node.id in functions}
        if dependencies <= names:
            break
        names.update(dependencies)
    nodes = [copy.deepcopy(functions[name]) for name in sorted(names)]
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id.startswith("CUSTOM_SETTING")
                                               for target in node.targets):
            nodes.append(copy.deepcopy(node))
    handler = ast.parse((root / "models/sensenova_u1/sensenova_u1_handler.py").read_text())
    nodes.append(copy.deepcopy(next(node for node in handler.body if isinstance(node, ast.Assign)
                                    and any(isinstance(target, ast.Name) and target.id == "SELF_CORRECTION_SETTING"
                                            for target in node.targets))))
    namespace = {"re": re}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(root / "wgp.py"), "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace["collect_custom_settings_from_inputs"], namespace["SELF_CORRECTION_SETTING"]


class NativeTransformer:
    def __init__(self, session):
        self.session = session
        self.calls = 0

    def self_correction_generate(self, tokenizer, prompt, images=None, cfg_scale=4.0,
                                timestep_shift=3.0, image_size=(1024, 1024), num_steps=50,
                                seed=0, callback=None, max_images=4, always_review=False):
        self.calls += 1
        session = self.session
        drawn = []
        for index in range(session.renders):
            session.callbacks.on_status("Drawing Draft" if index == 0 else "Drawing Revision")
            image = Tensor((1, 3, image_size[1], image_size[0]))
            if callback:
                callback(-1, None)
                callback(0, image)
            drawn.append(image)
            if session.outcome == "native_error":
                raise RuntimeError("native memory exhaustion after draft")
            if session.outcome == "cancel_after_draft":
                session.plugin._cancel_requested_by_midom = True
                break
            if index < session.renders - 1:
                session.callbacks.on_status("Reviewing Draft" if index == 0 else "Reviewing Revision")
                session.callbacks.on_status("Writing Critique")
        if session.outcome == "unknown_counts":
            drawn = UnknownSequence(drawn)
        return drawn, [""] + ["Fix the title."] * max(0, len(drawn) - 1) + [""]


class NativeSession:
    def __init__(self, plugin, root, *, renders=1, outcome="success", fmt="PNG", raw_review="native", native_overrides=None):
        self.plugin, self._root, self.renders, self.outcome = plugin, root, renders, outcome
        self.fmt, self.raw_review, self.submitted = fmt, raw_review, []
        self.native_overrides = copy.deepcopy(native_overrides or {})
        generate, self.native_globals = factory_method()
        self.pipeline = type("NativeFactoryForTest", (), {"generate": generate})()
        self.pipeline.transformer = NativeTransformer(self)
        self.pipeline.text_encoder = types.SimpleNamespace()
        self.pipeline.tokenizer, self.pipeline._interrupt = object(), False
        self.collect_custom_settings, self.correction_setting = native_custom_settings()
        self.definition = {"vae_block_size": 32, "custom_settings": [self.correction_setting]}
        self.config = {"self_correction": "Always Keep Draft", "multi_prompts_gen_type": "PG"}

        def call(model_def, label, fn, *args, **kwargs):
            result = fn(*args, **kwargs)
            if self.outcome == "factory_error_after_return":
                raise RuntimeError("native factory failed after drawing")
            return result

        def generate_media(task=None, *, client_id, model_type, prompt, **settings):
            if self.outcome == "missing_execution":
                return None
            width, height = map(int, settings["resolution"].split("x"))
            def callback(step, image, *args, **kwargs):
                self.callbacks.on_progress(types.SimpleNamespace(
                    phase="inference", status="Drawing Draft" if len(self.submitted) == 1 else "Drawing Revision",
                    progress=55, current_step=max(0, step), total_steps=settings["num_inference_steps"]))
            native = dict(input_prompt=native_prompt_parser()(prompt, settings["multi_prompts_gen_type"])[0],
                batch_size=settings["batch_size"], width=width, height=height,
                input_ref_images=[Image.open(path).convert("RGB") for path in settings.get("image_refs", [])],
                sampling_steps=settings["num_inference_steps"], guide_scale=settings["guidance_scale"],
                shift=settings["flow_shift"], seed=settings["seed"], custom_settings=settings["custom_settings"], callback=callback)
            native.update(copy.deepcopy(self.native_overrides))
            return self.module.call_with_default_device(self.definition, model_type, self.pipeline.generate, **native)

        self.module = types.SimpleNamespace(generate_media=generate_media, call_with_default_device=call,
            get_model_def=lambda model: self.definition, server_config=self.config, WanGP_version="20.20")

    def _ensure_runtime(self):
        return types.SimpleNamespace(module=self.module)

    def submit_task(self, settings, callbacks):
        assert all(not key.startswith("_midom_") for key in settings)
        assert settings["_api"]["return_side_files"] is True
        self.callbacks = callbacks
        self.submitted.append(copy.deepcopy(settings))
        settings = copy.deepcopy(settings)
        self.normalized_custom_settings, error = self.collect_custom_settings(
            self.definition, {**settings, "audio_prompt_type": "", "model_mode": None}, strict=True)
        assert error is None
        settings["custom_settings"] = copy.deepcopy(self.normalized_custom_settings)
        if self.outcome == "native_bound_changed":
            self.native_globals["_MAX_IMAGES"] = 5
        output = self.module.generate_media(None, **settings)
        path = Path(settings["image_refs"][0]) if self.outcome == "source_echo" else self._root / "native_seed42.png"
        if self.outcome != "source_echo":
            Image.new("RGB", (1280, 720), (20, 60, 90)).save(path, format=self.fmt)
        side_files = {path.stem + suffix: data for suffix, data in (output or {}).get("side_files", {}).items()}
        if self.raw_review != "native":
            side_files = {} if self.raw_review is None else {path.stem + "_critique.txt": self.raw_review}
        client = "wrong-job" if self.outcome == "wrong_client" else settings["client_id"]
        native_path = str(path.relative_to(self._root)) if self.outcome != "source_echo" else str(path)
        artifacts = [types.SimpleNamespace(path=native_path, media_type="image",
                                           client_id=client, side_files=side_files)]
        if self.outcome == "duplicate_alias":
            artifacts.append(types.SimpleNamespace(path=str(path), media_type="image", client_id=client, side_files=side_files))
        files = [str(path)]
        if self.outcome == "extra_image":
            extra = self._root / "distinct.png"
            extra.write_bytes(path.read_bytes())
            files.append(str(extra))
        if self.outcome == "missing_api_artifact":
            artifacts = []
        errors = ["late native error"] if self.outcome == "errors_with_success" else []
        self.result = types.SimpleNamespace(success=True, cancelled=self.outcome == "cancelled", errors=errors,
                                             generated_files=files, artifacts=artifacts)
        return types.SimpleNamespace(result=lambda: self.result)


def run_job(bridge, tmp_path, monkeypatch, *, case_id="automatic_zero", **session_options):
    module, plugin, connection = bridge
    case = copy.deepcopy(next(case for case in JOBS["enabled"] if case["case_id"] == case_id))
    job = case["claim"]
    job["_midom_sensenova_candidate"] = case["candidate"]
    session = NativeSession(plugin, tmp_path, **session_options)
    plugin._get_generation_session = lambda: session
    plugin._wait_for_wangp_result = lambda connection, job_id, handle, callbacks: handle.result()
    plugin._ensure_job_flow_enabled = lambda: None
    plugin._reset_idle_backoff_for_active_use = lambda *args, **kwargs: None
    plugin._capture_qwen_multi_angle_runtime_diagnostics = lambda *args, **kwargs: None
    plugin._capture_qwen21_native_rgba_runtime_diagnostics = lambda *args, **kwargs: None
    if job["inputs"]:
        def download(connection, job, temp_dir):
            result = []
            for item in job["inputs"]:
                path = Path(temp_dir) / f"source-{item['input_id']}.png"
                Image.new("RGB", (64, 32), (20, 60, 90)).save(path)
                result.append({**item, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            return result
        plugin._download_job_inputs = download
    updates, uploads = [], []
    plugin._post_job_update = lambda connection, job_id, status, payload: updates.append((status, copy.deepcopy(payload)))
    def upload(url, **kwargs):
        name, reader, mime = kwargs["files"]["file"]
        data = reader.read()
        assert kwargs["data"]["sha256"] == hashlib.sha256(data).hexdigest()
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            assert image.size == (1280, 720) and image.mode == "RGB"
        uploads.append({"sha256": kwargs["data"]["sha256"], "mime_type": mime, "filename": name})
        if session.outcome == "cancel_during_upload":
            plugin._cancel_requested_by_midom = True
        elif session.outcome == "stop_during_upload":
            plugin._stop_event.set()
        return types.SimpleNamespace(status_code=200, json=lambda: {"artifact_id": 9001, "file_id": 9101, "artifact_index": 0})
    monkeypatch.setattr(module.requests, "post", upload)
    original_generate, original_call = session.module.generate_media, session.module.call_with_default_device
    plugin._run_job(connection, job)
    assert session.module.generate_media is original_generate and session.module.call_with_default_device is original_call
    assert "self_correction_generate" not in vars(session.pipeline.transformer)
    assert session.config == {"self_correction": "Always Keep Draft", "multi_prompts_gen_type": "PG"}
    assert session.definition == {"vae_block_size": 32, "custom_settings": [session.correction_setting]}
    terminal = [(status, payload) for status, payload in updates if status in {"complete", "fail"}]
    assert len(terminal) == 1
    return plugin, session, uploads, terminal[0], updates


def test_discovery_matches_the_frozen_revision_without_changing_fixtures(bridge):
    module, plugin, _ = bridge
    assert model_capability(plugin) == DISCOVERY["model_capability"]
    assert model_capability(plugin, module.SENSENOVA_MODEL_ID) == DISCOVERY["unchanged_u15_capability"]


def test_native_split_encoder_pinning_follows_the_current_correction_mode(bridge, tmp_path):
    generate, _ = factory_method()
    if "text_encoder" not in generate.__code__.co_names:
        pytest.skip("Native SenseNova predates the separate text encoder")
    session = NativeSession(bridge[1], tmp_path)
    session.callbacks = types.SimpleNamespace(on_status=lambda *args: None)
    session.pipeline.transformer.t2i_generate = lambda *args, **kwargs: Tensor(
        (1, 3, kwargs["image_size"][1], kwargs["image_size"][0]))
    for mode, pinned in (("Enabled", True), ("Disabled", False), ("Always", True)):
        session.pipeline.generate(input_prompt="One infographic.", width=1280, height=720,
                                  custom_settings={"self_correction": mode})
        assert session.pipeline.text_encoder._mm_pinned_pool is pinned


@pytest.mark.parametrize("case", JOBS["enabled"], ids=lambda case: case["case_id"])
def test_all_frozen_enabled_candidate_claim_pairs_validate(bridge, case):
    _, plugin, connection = bridge
    assert plugin._candidate_incompatibility_reason(case["candidate"], connection) is None
    job = copy.deepcopy(case["claim"])
    job["_midom_sensenova_candidate"] = copy.deepcopy(case["candidate"])
    settings = plugin._validate_job(job, connection)
    for key, value in case["expected_native_settings"].items():
        assert settings[key] == value


@pytest.mark.parametrize("mode", ["automatic_zero", "always_zero", "always_revision", "revision_ceiling", "automatic_eight", "always_four"])
@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_native_factory_through_upload_and_completion(bridge, tmp_path, monkeypatch, mode, fmt):
    renders = 4 if mode == "revision_ceiling" else 2 if mode in ("always_revision", "always_four") else 1
    _, session, uploads, terminal, updates = run_job(bridge, tmp_path, monkeypatch, case_id=mode, renders=renders, fmt=fmt)
    assert terminal[0] == "complete", terminal
    assert len(uploads) == len(session.submitted) == session.pipeline.transformer.calls == 1
    assert "sensenova_kv_cache" in session.submitted[0]["custom_settings"]
    assert session.normalized_custom_settings == {
        "self_correction": session.submitted[0]["custom_settings"]["self_correction"]}
    metadata = terminal[1]["generation_metadata"]["self_correction"]
    assert set(metadata) == SELF_FIELDS
    assert metadata["observed_render_count"] == renders and metadata["observed_revision_count"] == renders - 1
    assert metadata["native_call_completed"] is True and metadata["text_accuracy"] == "not_verified"
    assert metadata["artifact_sha256"] == uploads[0]["sha256"]
    assert all(payload["progress"] == 0 for status, payload in updates if status == "progress")
    reference = copy.deepcopy(next(case for case in COMPLETIONS["cases"] if case["case_id"] == mode))
    reference["payload"] = terminal[1]
    reference["received_artifact"].update(artifact_id=9001, file_id=9101, sha256=uploads[0]["sha256"])
    assert completion_error(reference) is None


@pytest.mark.parametrize("outcome", ["native_error", "cancel_after_draft", "cancelled", "missing_execution",
                                    "wrong_client", "extra_image", "native_bound_changed", "factory_error_after_return",
                                    "missing_api_artifact", "errors_with_success"])
def test_failures_never_deliver_saved_drafts_or_retry(bridge, tmp_path, monkeypatch, outcome):
    _, session, uploads, terminal, _ = run_job(bridge, tmp_path, monkeypatch, outcome=outcome)
    assert terminal[0] == "fail", terminal
    assert not uploads and len(session.submitted) == 1
    assert session.pipeline.transformer.calls <= 1


@pytest.mark.parametrize("field,value", [
    ("batch_size", 2), ("batch_size", True), ("sampling_steps", 49), ("sampling_steps", 50.0),
    ("guide_scale", 1.0), ("shift", 7.0), ("width", 1280), ("height", 720),
    ("custom_settings", {"self_correction": "Disabled"}),
    ("custom_settings", {"self_correction": "Always"}),
    ("custom_settings", {"self_correction": "Keep Draft"}),
    ("custom_settings", {"self_correction": "Enabled", "sensenova_kv_cache": "Enabled"}),
    ("custom_settings", {"self_correction": "Enabled", "unrelated": "do not log this value"}),
    ("custom_settings", None),
])
def test_normalized_recipe_still_rejects_real_changes(bridge, tmp_path, monkeypatch, field, value):
    _, session, uploads, (status, payload), _ = run_job(
        bridge, tmp_path, monkeypatch, native_overrides={field: value})
    assert status == "fail" and not uploads
    assert field in payload["message"] and "changed before correction execution" in payload["message"]
    assert session.pipeline.transformer.calls == 0 and len(session.submitted) == 1
    assert "do not log this value" not in payload["message"]


@pytest.mark.parametrize("case_id,mode", [("automatic_zero", "Enabled"), ("always_zero", "Always")])
def test_preserved_disabled_cache_key_is_also_compatible(bridge, tmp_path, monkeypatch, case_id, mode):
    _, _, uploads, (status, payload), _ = run_job(bridge, tmp_path, monkeypatch, case_id=case_id,
        native_overrides={"custom_settings": {"self_correction": mode, "sensenova_kv_cache": "Disabled"}})
    assert status == "complete", payload
    assert len(uploads) == 1


@pytest.mark.parametrize("case_id", ["ordered_references", "primary_reference"])
def test_reference_jobs_keep_order_and_native_mode(bridge, tmp_path, monkeypatch, case_id):
    _, session, uploads, terminal, _ = run_job(bridge, tmp_path, monkeypatch, case_id=case_id)
    assert terminal[0] == "complete", terminal
    assert len(uploads) == 1
    metadata = terminal[1]["generation_metadata"]
    assert [item["sequence"] for item in metadata["ordered_reference_inputs"]] == list(range(len(metadata["ordered_reference_inputs"])))
    if case_id == "primary_reference":
        assert session.submitted[0]["video_prompt_type"] == "KI"
    else:
        assert session.submitted[0]["video_prompt_type"] == "I"


def test_source_echo_cannot_be_delivered_as_corrected_output(bridge, tmp_path, monkeypatch):
    _, _, uploads, terminal, _ = run_job(bridge, tmp_path, monkeypatch, case_id="ordered_references", outcome="source_echo")
    assert terminal[0] == "fail" and not uploads
    assert "source echo" in terminal[1]["message"]


@pytest.mark.parametrize("outcome", ["cancel_during_upload", "stop_during_upload"])
def test_cancellation_during_upload_cannot_complete(bridge, tmp_path, monkeypatch, outcome):
    _, session, uploads, (status, payload), _ = run_job(bridge, tmp_path, monkeypatch, outcome=outcome)
    assert len(uploads) == 1 and status == "fail"
    assert "cancelled" in payload["message"].lower()
    assert len(session.submitted) == 1


@pytest.mark.parametrize("outcome", ["unknown_counts", "duplicate_alias"])
def test_unknown_counts_and_canonical_aliases_can_complete(bridge, tmp_path, monkeypatch, outcome):
    _, _, uploads, terminal, _ = run_job(bridge, tmp_path, monkeypatch, outcome=outcome)
    assert terminal[0] == "complete", terminal
    assert len(uploads) == 1
    if outcome == "unknown_counts":
        metadata = terminal[1]["generation_metadata"]["self_correction"]
        assert metadata["observed_render_count"] is metadata["observed_revision_count"] is None


@pytest.mark.parametrize("case", [case for case in REVIEWS["cases"] if case["source"] == "api_bytes"], ids=lambda case: case["case_id"])
def test_api_review_processing_matches_frozen_bytes(bridge, case):
    _, plugin, _ = bridge
    assert plugin._sensenova_self_correction_review(materialize_bytes(case["byte_recipe"])) == case["expected"]


@pytest.mark.parametrize("raw", [None, b"", b"\xff", b"A" * 65536, b"A" * 65537],
                         ids=["missing", "empty", "invalid_utf8", "at_limit", "overflow"])
def test_unavailable_review_does_not_fail_valid_native_delivery(bridge, tmp_path, monkeypatch, raw):
    _, _, uploads, terminal, _ = run_job(bridge, tmp_path, monkeypatch, raw_review=raw)
    assert terminal[0] == "complete", terminal
    assert len(uploads) == 1
    record = terminal[1]["generation_metadata"]["self_correction"]
    assert {key: record[key] for key in review_fields(raw)} == review_fields(raw)


@pytest.mark.parametrize("change", ["drop", "mode", "profile", "model"])
def test_claim_cannot_downgrade_or_reinterpret_candidate(bridge, change):
    module, plugin, connection = bridge
    case = copy.deepcopy(JOBS["enabled"][2])
    job = case["claim"]
    job["_midom_sensenova_candidate"] = case["candidate"]
    if change == "drop":
        del job["generation"]["self_correction"]
    elif change == "mode":
        job["generation"]["self_correction"]["mode"] = "automatic"
    elif change == "profile":
        job["generation"]["accelerator_profile_id"] = "standard"
    else:
        job["model_id"] = module.SENSENOVA_MODEL_ID
    with pytest.raises(ValueError, match="mismatch|downgrade"):
        plugin._validate_job(job, connection)


@pytest.mark.parametrize("case", [case for case in REJECTIONS["cases"] if case["scope"] in ("candidate_and_claim", "claim_only", "candidate_only")], ids=lambda case: case["case_id"])
def test_frozen_request_rejections_reach_actual_validators(bridge, case):
    _, plugin, connection = bridge
    job = copy.deepcopy(JOBS["off"] if case["base_case_id"] == "off" else next(
        job for job in JOBS["enabled"] if job["case_id"] == case["base_case_id"]))
    if case["scope"] == "candidate_only":
        set_path(job["candidate"], case["set_path"], case["value"])
        assert plugin._candidate_incompatibility_reason(job["candidate"], connection)
    else:
        set_path(job["claim"], case["set_path"], case["value"])
        if case["scope"] == "candidate_and_claim":
            path = case["set_path"]
            path = "summary." + path[len("generation."):] if path.startswith("generation.") else {"output.count": "summary.output_count"}.get(path, path)
            set_path(job["candidate"], path, case["value"])
            assert plugin._candidate_incompatibility_reason(job["candidate"], connection)
        job["claim"]["_midom_sensenova_candidate"] = job["candidate"]
        with pytest.raises(ValueError):
            plugin._validate_job(job["claim"], connection)


def test_progress_matches_frozen_stage_local_events(bridge):
    _, plugin, connection = bridge
    calls = []
    plugin._post_job_update = lambda connection, job_id, status, payload: calls.append(payload)
    callbacks = plugin._callbacks_for_job(connection, 2603, {"_midom_sensenova_self_correction": True})
    for event in PROGRESS["events"]:
        callbacks.on_progress(types.SimpleNamespace(**{**event, "progress": 88}))
    assert calls == PROGRESS["events"]
    assert callbacks.progress_value() == 0


def test_native_generic_steps_retain_only_the_observed_correction_stage(bridge):
    _, plugin, connection = bridge
    calls = []
    record = {"native_call_completed": False}
    plugin._post_job_update = lambda connection, job_id, status, payload: calls.append(copy.deepcopy(payload))
    callbacks = plugin._callbacks_for_job(connection, 2603, {"_midom_sensenova_self_correction": record})
    def event(status, current=1, total=50):
        callbacks.on_progress(types.SimpleNamespace(status=status, phase="inference", progress=70,
                                                    current_step=current, total_steps=total))
    event("Drawing Draft", 0)
    event("Denoising | 2s / 8s", 12)
    assert calls[-1]["phase"] == "drawing_draft" and calls[-1]["current_step"] == 12
    event("Reviewing Draft")
    event("VAE Encoding", 20, 100)
    assert calls[-1]["phase"] == "reviewing_draft" and calls[-1]["total_steps"] is None
    event("Writing Critique", 150, 4096)
    assert calls[-1]["phase"] == "writing_critique" and calls[-1]["current_step"] is None
    event("Drawing Revision", 0)
    event("Denoising", 1)
    assert calls[-1]["phase"] == "drawing_revision" and calls[-1]["current_step"] == 1
    record["native_call_completed"] = True
    event("Saving File final.png")
    assert calls[-1]["phase"] == "inference"
    assert all(payload["progress"] == 0 for payload in calls)


def test_correction_progress_429_is_nonfatal_and_keeps_latest_stage(progress):
    f = progress
    f.replies.append(f.response(429, retry="4"))
    callbacks = f.plugin._callbacks_for_job(f.connection, 1811, {"_midom_sensenova_self_correction": True})
    callbacks.on_status("Drawing Draft")
    reporter = f.plugin._job_progress[1]
    reporter.flush_due()
    callbacks.on_status("Reviewing Draft")
    callbacks.on_status("Writing Critique")
    assert reporter.error is None
    f.clock.now += 4
    reporter.flush_due()
    assert len(f.posts) == 2 and f.posts[-1][2]["phase"] == "writing_critique"
    assert f.posts[-1][2]["progress"] == 0 and not f.plugin._stop_event.is_set()


@pytest.mark.parametrize("case", BOUNDARIES["preview_envelope_shrink"])
def test_real_preview_fitter_uses_the_combined_metadata_budget(bridge, case):
    _, plugin, _ = bridge
    source = next(item for item in REVIEWS["cases"] if item["case_id"] == case["review_case_id"])
    raw = materialize_bytes(source["byte_recipe"])
    generation = copy.deepcopy(COMPLETIONS["cases"][0]["payload"]["generation_metadata"])
    generation["self_correction"].update(review_fields(raw, preview_limit=0))
    processing = sized_object(32768 - len(wire_bytes(generation)) - case["serialized_preview_room_bytes"])
    generation["self_correction"].update(plugin._sensenova_self_correction_review(raw))
    original_hash = generation["self_correction"]["review_sha256"]
    plugin._fit_sensenova_self_correction_metadata(generation, processing)
    assert len(wire_bytes(generation)) + len(wire_bytes(processing)) == 32768
    assert len(generation["self_correction"]["review_preview"].encode("utf-8")) == case["expected_preview_bytes"]
    assert generation["self_correction"]["review_sha256"] == original_hash


@pytest.mark.parametrize("case", BOUNDARIES["completion_envelopes"], ids=lambda case: case["case_id"])
def test_real_metadata_byte_boundaries(bridge, case):
    _, plugin, _ = bridge
    metadata = sized_object(case["generation_bytes"])
    processing = sized_object(case["processing_bytes"]) if case["processing_bytes"] else {}
    if case["expected"] is None:
        plugin._fit_sensenova_self_correction_metadata(metadata, processing)
    else:
        with pytest.raises(ValueError):
            plugin._fit_sensenova_self_correction_metadata(metadata, processing)


@pytest.mark.parametrize("case", BOUNDARIES["completion_depths"])
def test_real_metadata_depth_boundaries(bridge, case):
    _, plugin, _ = bridge
    if case["expected"] is None:
        plugin._fit_sensenova_self_correction_metadata({}, nested_object(case["depth"]))
    else:
        with pytest.raises(ValueError):
            plugin._fit_sensenova_self_correction_metadata({}, nested_object(case["depth"]))


@pytest.mark.parametrize("case", BOUNDARIES["completion_strings"])
def test_real_metadata_string_boundaries(bridge, case):
    _, plugin, _ = bridge
    value = {"value": "x" * case["characters"]}
    if case["expected"] is None:
        plugin._fit_sensenova_self_correction_metadata(value)
    else:
        with pytest.raises(ValueError):
            plugin._fit_sensenova_self_correction_metadata(value)


def test_native_observation_is_client_scoped_and_preserves_existing_override(bridge, tmp_path):
    _, plugin, connection = bridge
    settings = plugin._validate_job(JOBS["enabled"][0]["claim"], connection)
    session = NativeSession(plugin, tmp_path)
    session.callbacks = types.SimpleNamespace(on_status=lambda *args: None, on_progress=lambda *args: None)
    session.submitted.append({})
    original = session.pipeline.transformer.self_correction_generate
    session.pipeline.transformer.self_correction_generate = original
    submitted = {key: value for key, value in settings.items() if not key.startswith("_midom_")}
    with plugin._sensenova_self_correction_execution(session, settings):
        other = dict(submitted, client_id="unrelated-client")
        session.module.generate_media(None, **other)
        assert settings["_midom_sensenova_self_execution"]["native_calls"] == 0
        session.module.generate_media(None, **submitted)
    assert settings["_midom_sensenova_self_execution"]["native_calls"] == 1
    assert session.pipeline.transformer.self_correction_generate is original
    assert session.pipeline.transformer.calls == 2
