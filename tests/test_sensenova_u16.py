import ast
import copy
import hashlib
import io
import json
import os
import types
from pathlib import Path

import pytest
from PIL import Image

from test_sensenova_prompt_limit import load_plugin_module
from test_sensenova_resolution_budget import resolutions


MODEL = "sensenova_u1_6_8b_mot"
PROFILES = ["standard", "sensenova_u1_6_official_8_step", "sensenova_u1_6_official_4_step"]
BRIEF = '''Create one infographic, not several separate images.
Title: "A DAY IN DENVER"
Subtitle: "Walk, learn, create."

Left panel: "MORNING" above a mountain illustration.
Center panel: "AFTERNOON" with three clearly labeled activities.
Right panel: "EVENING" above a theater illustration.

Footer: "Made for Blake"
Keep every title, caption and panel in the same balanced poster.'''


def claim(profile="standard", *, size=(1280, 720), mode="none", references=0):
    return {
        "job_id": 1601, "model_id": MODEL, "media_type": "image", "prompt": BRIEF,
        "target": {"org_id": 2, "project_id": 3, "requested_by_user_id": 4},
        "generation": {"accelerator_profile_id": profile, "reference_mode": mode,
                       "native_high_res_render": True, "prompt_enhancement_by_worker": False,
                       "options": {"multi_prompts_gen_type": "FG"}, "seed": 42},
        "inputs": [{"input_id": 100 + i, "kind": "reference_image", "sequence": i,
                    "role": "source_image" if i == 0 else "supporting_reference",
                    "mime_type": "image/png"} for i in range(references)],
        "output": {"count": 1, "width": size[0], "height": size[1], "format": "png", "color_mode": "rgb"},
    }


def candidate(job):
    return {"job_id": job["job_id"], "worker_id": 7, "org_id": 2, "project_id": 3,
            "requested_by_user_id": 4, "media_type": "image", "model_id": job["model_id"],
            "summary": {**copy.deepcopy(job["generation"]), "reference_image_count": len(job["inputs"]),
                        "control_image_count": 0, "mask_image_count": 0, "output_count": job["output"]["count"],
                        "output_width": job["output"]["width"], "output_height": job["output"]["height"],
                        "output_format": job["output"]["format"], "output_color_mode": "rgb"}}


def make_bridge(module):
    plugin = module.AwsWorkerBridgePlugin()
    plugin._log = lambda *args, **kwargs: None
    plugin._find_lora_relative_path = lambda folder, name: name
    plugin._curated_tools_for_model = lambda model_id: []
    plugin._fish_audio_capabilities = lambda: []
    plugin._audio_output_mime_types = lambda: ["audio/wav"]
    plugin._seedvc_speech_available = lambda: False
    plugin._h3_video_capability = lambda: {}
    plugin._ltx_video_capability = lambda *args: {}
    for name in ("_event_video_processing_capability", "_storyboard_ffmpeg_processing_capability",
                 "_flashvsr_image_processing_capability", "_ltx25_alpha_matte_processing_capability",
                 "_matanyone_v2_alpha_matte_processing_capability", "_sam_click_seed_mask_processing_capability"):
        setattr(plugin, name, lambda: None)
    return plugin


@pytest.fixture
def bridge():
    module = load_plugin_module()
    plugin = make_bridge(module)
    connection = module.ConnectionContext("worker-7", "https://midom.test", 7, "test-token", 2, 3, 4,
                                          "test-machine", 1, "2099-01-01T00:00:00Z")
    return module, plugin, connection


def model_capability(plugin, model=MODEL):
    return next(item for item in plugin._capabilities()["models"] if item.get("model_id") == model)


def assert_pass1_capability_preserved(actual, expected):
    actual = copy.deepcopy(actual)
    correction = actual["limits"].pop("self_correction_contracts")
    assert list(correction) == ["sensenova_u16_text_self_correction_v1"]
    for profile, baseline in zip(actual["accelerator_profiles"], expected["accelerator_profiles"]):
        assert "Self-correction is off by default." in profile["description"]
        profile["description"] = baseline["description"]
    assert actual == expected


def test_additive_discovery_and_legacy_recipe(bridge):
    module, plugin, _ = bridge
    new = model_capability(plugin)
    old = model_capability(plugin, module.SENSENOVA_MODEL_ID)
    assert new["display_name"] == "SenseNova U1.6 8B MoT"
    assert new["limits"]["max_steps"] == 50 and new["limits"]["max_prompt_chars"] == 8000
    assert new["limits"]["reference_modes"] == sorted(module.SENSENOVA_REFERENCE_MODES)
    assert new["limits"]["internal_render_resolutions"] == module.SENSENOVA_INTERNAL_RENDER_RESOLUTIONS
    assert new["limits"]["prompt_processing_modes"] == ["FG"]
    assert new["limits"]["output_mime_types"] == ["image/jpeg", "image/png", "image/webp"]
    assert new["limits"]["self_correction_contracts"][module.SENSENOVA_SELF_CORRECTION_CONTRACT] == plugin._sensenova_self_correction_capability()
    assert [p["profile_id"] for p in new["accelerator_profiles"]] == PROFILES
    assert [p["steps"] for p in new["accelerator_profiles"]] == [50, 8, 4]
    assert [p["guidance_scale"] for p in new["accelerator_profiles"]] == [4.0, 1.0, 1.0]
    assert all(p["available"] for p in new["accelerator_profiles"])
    assert old["accelerator_profiles"][1]["steps"] == 12
    assert old["accelerator_profiles"][1]["profile_id"] == module.SENSENOVA_ACCELERATOR_PROFILE_ID
    assert "steps" not in old["accelerator_profiles"][0]
    assert "recipe_version" not in old["limits"]


def test_handoff_examples_match_executable_capabilities_and_claims(bridge):
    module, plugin, connection = bridge
    examples = json.loads((Path(__file__).parent / "fixtures/sensenova_u16_pass1_examples.json").read_text())
    assert_pass1_capability_preserved(model_capability(plugin), examples["capability"])
    assert model_capability(plugin, module.SENSENOVA_MODEL_ID) == examples["legacy_u15_capability"]
    for case in examples["profiles"]:
        assert plugin._candidate_incompatibility_reason(case["candidate"], connection) is None
        settings = plugin._validate_job(case["claim"], connection)
        assert {key: settings[key] for key in case["expected_native_recipe"]} == case["expected_native_recipe"]
    edit = examples["ordered_reference_edit"]
    assert plugin._candidate_incompatibility_reason(edit["candidate"], connection) is None
    assert plugin._validate_job(edit["claim"], connection)["_midom_sensenova_reference_image_count"] == 3
    missing = examples["unavailable_accelerator"]
    plugin._find_lora_relative_path = lambda *args: ""
    assert_pass1_capability_preserved(model_capability(plugin), missing["capability"])
    assert plugin._candidate_incompatibility_reason(missing["candidate"], connection) == missing["candidate_error"]
    with pytest.raises(ValueError) as error:
        plugin._validate_job(missing["claim"], connection)
    assert str(error.value) == missing["claim_error"]


@pytest.mark.parametrize("field,value", [("count", True), ("count", 1.5), ("count", 0),
    ("format", {}), ("format", "gif"), ("color_mode", "rgba"), ("width", 1280.0)])
def test_malformed_output_is_rejected(bridge, field, value):
    _, plugin, connection = bridge
    job = claim()
    job["output"][field] = value
    with pytest.raises(ValueError):
        plugin._validate_job(job, connection)


@pytest.mark.parametrize("kind", ["control_image", "mask_image", "source_audio"])
def test_unsupported_inputs_rejected_before_download(bridge, kind):
    _, plugin, connection = bridge
    job = claim(references=1, mode="use_reference_images")
    job["inputs"][0]["kind"] = kind
    with pytest.raises(ValueError, match="reference_image"):
        plugin._validate_job(job, connection)


@pytest.mark.parametrize("steps", [1, 40, 50])
def test_standard_manual_steps_are_validated_and_reported_without_a_40_step_cap(bridge, steps):
    _, plugin, connection = bridge
    job = claim()
    job["generation"]["steps"] = steps
    settings = plugin._validate_job(job, connection)
    assert settings["num_inference_steps"] == steps
    metadata = plugin._build_generation_metadata(settings, types.SimpleNamespace(), [])
    assert metadata["num_inference_steps"] == steps


@pytest.mark.parametrize("profile", PROFILES[1:])
def test_accelerator_step_override_cannot_change_fixed_recipe(bridge, profile):
    _, plugin, connection = bridge
    job = claim(profile)
    job["generation"]["steps"] = 12
    assert plugin._candidate_incompatibility_reason(candidate(job), connection)
    with pytest.raises(ValueError, match="match the selected"):
        plugin._validate_job(job, connection)


@pytest.mark.parametrize("profile,steps,guidance", zip(PROFILES, [50, 8, 4], [4.0, 1.0, 1.0]))
@pytest.mark.parametrize("size", [(1280, 720), (720, 1280), (1024, 1024), (2048, 2048)])
def test_serialized_candidate_claim_recipe_agree(bridge, profile, steps, guidance, size):
    module, plugin, connection = bridge
    job = json.loads(json.dumps(claim(profile, size=size)))
    queued = json.loads(json.dumps(candidate(job)))
    assert plugin._candidate_incompatibility_reason(queued, connection) is None
    settings = plugin._validate_job(job, connection)
    assert settings["model_type"] == MODEL
    assert settings["num_inference_steps"] == steps
    assert settings["guidance_scale"] == guidance and settings["flow_shift"] == 3.0
    assert settings["custom_settings"]["self_correction"] == "Disabled"
    assert settings["multi_prompts_gen_type"] == "FG" and settings["prompt"] == BRIEF
    assert settings["resolution"] == module.SENSENOVA_INTERNAL_RENDER_RESOLUTIONS[f"{size[0]}x{size[1]}"]
    assert settings["_midom_accelerator_profile_id"] == queued["summary"]["accelerator_profile_id"]
    assert settings["activated_loras"] == ([] if profile == "standard" else module.ACCELERATOR_PROFILE_BY_ID[profile]["lora_filenames"])
    plugin._assert_sensenova_u16_submission(settings)


@pytest.mark.parametrize("field,value", [
    ("self_correction", "Enabled"), ("self_correction", "Always"),
    ("self_correction", {"contract_version": "future", "mode": "automatic"}),
    ("self_correction", None), ("custom_settings", {"self_correction": "Enabled"}),
    ("options", {"multi_prompts_gen_type": "PG"}), ("options", {"multi_prompts_gen_type": "G"}),
    ("options", {"self_correction": "Enabled"}), ("options", {"custom_settings": {"self_correction": "Always"}}),
    ("options", []), ("prompt_enhancement_by_worker", True), ("native_high_res_render", False),
    ("accelerator_profile_id", "missing"), ("accelerator_profile_id", "sensenova_u1_5_official_8_step"),
    ("accelerator_profile_id", None), ("steps", 51), ("steps", True), ("steps", 4.5),
    ("image_task", "masked_edit"),
])
def test_candidate_and_claim_reject_unsupported_selection(bridge, field, value):
    _, plugin, connection = bridge
    job = claim()
    job["generation"][field] = value
    assert plugin._candidate_incompatibility_reason(candidate(job), connection)
    with pytest.raises(ValueError):
        plugin._validate_job(job, connection)


@pytest.mark.parametrize("profile", PROFILES[1:])
def test_missing_accelerator_never_falls_back(bridge, profile):
    _, plugin, connection = bridge
    plugin._find_lora_relative_path = lambda folder, name: ""
    cap = model_capability(plugin)
    entry = next(p for p in cap["accelerator_profiles"] if p["profile_id"] == profile)
    assert entry["available"] is False
    assert entry["unavailable_reason"] == "required_accelerator_files_not_installed"
    job = claim(profile)
    assert "not available" in plugin._candidate_incompatibility_reason(candidate(job), connection)
    with pytest.raises(ValueError, match="not available"):
        plugin._validate_job(job, connection)


@pytest.mark.parametrize("profile", PROFILES[1:])
def test_u16_profiles_cannot_run_as_u15(bridge, profile):
    module, plugin, connection = bridge
    job = claim(profile)
    job["model_id"] = module.SENSENOVA_MODEL_ID
    with pytest.raises(ValueError, match="Unsupported accelerator"):
        plugin._validate_job(job, connection)
    definition = module.ACCELERATOR_PROFILE_BY_ID[profile]
    assert definition["lora_dir"] == module.SENSENOVA_MODEL_ID
    assert all("U1.6" in name for name in definition["lora_filenames"])


@pytest.mark.parametrize("location,available", [("shared", True), ("u16_directory", False), ("u15_only", False)])
def test_real_shared_lora_directory_resolution(bridge, tmp_path, monkeypatch, location, available):
    module, plugin, connection = bridge
    root = tmp_path / "WanGP"
    monkeypatch.setattr(module, "__file__", str(root / "plugins/bridge/plugin.py"))
    profile = module.ACCELERATOR_PROFILE_BY_ID[PROFILES[1]]
    folder = root / "loras" / (MODEL if location == "u16_directory" else module.SENSENOVA_MODEL_ID) / "loras_accelerators"
    folder.mkdir(parents=True)
    filename = module.SENSENOVA_ACCELERATOR_LORA_FILENAME if location == "u15_only" else profile["lora_filenames"][0]
    (folder / filename).write_bytes(b"synthetic-lora-path-test-not-weights")
    plugin._find_lora_relative_path = types.MethodType(module.AwsWorkerBridgePlugin._find_lora_relative_path, plugin)
    resolved, missing = plugin._resolve_accelerator_loras(profile)
    assert bool(resolved) is available
    if available:
        settings = plugin._validate_job(claim(PROFILES[1]), connection)
        assert settings["activated_loras"] == ["loras_accelerators/" + filename]
        plugin._assert_sensenova_u16_submission(settings)
    else:
        assert missing == profile["lora_filenames"]
        with pytest.raises(ValueError, match="not available"):
            plugin._validate_job(claim(PROFILES[1]), connection)


def test_native_preset_and_accelerator_definitions_match(bridge):
    module, _, _ = bridge
    root = Path(os.environ.get("WAN2GP_ROOT", Path(__file__).resolve().parents[3]))
    if not (root / "defaults" / (MODEL + ".json")).is_file():
        pytest.skip("Set WAN2GP_ROOT to verify native U1.6 presets")
    defaults = json.loads((root / "defaults" / (MODEL + ".json")).read_text())
    assert [defaults[key] for key in ("num_inference_steps", "guidance_scale", "flow_shift")] == [50, 4.0, 3.0]
    assert defaults["model"]["architecture"] == MODEL
    for profile_id, steps in zip(PROFILES[1:], (8, 4)):
        native = json.loads((root / "profiles" / MODEL / f"Official {steps}-Step Accelerator.json").read_text())
        profile = module.ACCELERATOR_PROFILE_BY_ID[profile_id]
        assert [profile["steps"], profile["guidance_scale"], profile["flow_shift"]] == [native[key] for key in (
            "num_inference_steps", "guidance_scale", "flow_shift")]
        assert [path.rsplit("/", 1)[-1] for path in native["activated_loras"]] == profile["lora_filenames"]


@pytest.mark.parametrize("field,value", [("batch_size", 2), ("repeat_generation", 2),
    ("multi_prompts_gen_type", "PG"), ("prompt_enhancer", "TI2"),
    ("custom_settings", {"self_correction": "Always"}), ("guidance_scale", 8.0)])
def test_submission_rejects_recipe_mutation(bridge, field, value):
    _, plugin, connection = bridge
    settings = plugin._validate_job(claim(), connection)
    settings[field] = value
    with pytest.raises(ValueError, match="submission|recipe"):
        plugin._assert_sensenova_u16_submission(settings)


@pytest.mark.parametrize("outcome", ["success", "submit_error", "cancelled"])
def test_exact_model_scoped_resolution_budget(bridge, resolutions, outcome):
    _, plugin, connection = bridge
    settings = plugin._validate_job(claim(), connection)
    definition = {"vae_block_size": 32}
    selected = []
    api = types.SimpleNamespace(_ensure_runtime=lambda: types.SimpleNamespace(module=types.SimpleNamespace(
        get_model_def=lambda model: selected.append(model) or definition)))
    try:
        with plugin._sensenova_high_resolution_budget(api, settings):
            resolutions.validate_agent_resolution(definition, settings["resolution"])
            if outcome != "success":
                raise RuntimeError(outcome)
    except RuntimeError as exc:
        assert str(exc) == outcome
    assert selected and set(selected) == {MODEL}
    assert definition == {"vae_block_size": 32}


@pytest.mark.parametrize("mode", ["use_reference_images", "first_reference_defines_dimensions"])
def test_ordered_reference_download_and_preparation(bridge, tmp_path, monkeypatch, mode):
    module, plugin, connection = bridge
    job = claim(mode=mode, references=3)
    job["inputs"] = [job["inputs"][2], job["inputs"][0], job["inputs"][1]]
    buf = io.BytesIO()
    Image.new("RGB", (320, 180), "red").save(buf, format="PNG")
    data = buf.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    for item in job["inputs"]:
        item["sha256"] = digest
    monkeypatch.setattr(module.requests, "get", lambda *args, **kwargs: types.SimpleNamespace(
        headers={"Content-Type": "image/png"}, raise_for_status=lambda: None,
        iter_content=lambda chunk_size: iter([data]), close=lambda: None))
    settings = plugin._validate_job(job, connection)
    downloaded = plugin._download_job_inputs(connection, job, str(tmp_path))
    plugin._apply_inputs_to_settings(settings, downloaded, job)
    assert [item["input_id"] for item in settings["_midom_sensenova_reference_inputs"]] == [100, 101, 102]
    assert [item["sha256"] for item in settings["_midom_sensenova_reference_inputs"]] == [digest] * 3
    assert settings["video_prompt_type"] == ("KI" if mode.startswith("first") else "I")
    if mode.startswith("first"):
        with Image.open(settings["image_refs"][0]) as image:
            assert image.size == (5440, 3072)


@pytest.mark.parametrize("references,mode", [(4, "use_reference_images"), (1, "none"), (0, "use_reference_images")])
def test_reference_count_and_mode_are_strict(bridge, references, mode):
    _, plugin, connection = bridge
    job = claim(references=references, mode=mode)
    assert plugin._candidate_incompatibility_reason(candidate(job), connection)
    with pytest.raises(ValueError):
        plugin._validate_job(job, connection)


def native_prompt_parser():
    root = Path(os.environ.get("WAN2GP_ROOT", Path(__file__).resolve().parents[3]))
    path = root / "shared/utils/prompt_parser.py"
    if not path.exists():
        pytest.skip("Set WAN2GP_ROOT for native FG parser verification")
    tree = ast.parse(path.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "split_prompt_units")
    namespace = {"ENHANCED_PROMPT_PREFIX": "!enhanced!\n"}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["split_prompt_units"]


def run_image(bridge, tmp_path, monkeypatch, profile="standard", fmt="PNG", outcome="success"):
    module, plugin, connection = bridge
    job = claim(profile)
    job["generation"].pop("options")  # The native preset is PG; the Bridge must override it without a caller hint.
    path = tmp_path / "native_seed42.png"
    Image.new("RGB", (5440, 3072), (20, 60, 90)).save(path, format=fmt)
    extra = tmp_path / "second_seed43.png"
    if outcome == "extra":
        extra.write_bytes(path.read_bytes())
    definition = {"vae_block_size": 32}
    config = {"self_correction": "Always Keep Draft", "multi_prompts_gen_type": "PG"}
    prior_config = copy.deepcopy(config)
    runtime = types.SimpleNamespace(get_model_def=lambda model: definition, server_config=config,
                                    WanGP_version="20.20", transformer_quantization="int8")
    submitted = []
    split = native_prompt_parser()
    result = types.SimpleNamespace(success=outcome != "error", cancelled=outcome == "cancelled",
        errors=["inference failed"] if outcome == "error" else [],
        generated_files=[str(path.relative_to(tmp_path))] + ([str(extra)] if outcome == "extra" else []),
        artifacts=[types.SimpleNamespace(path=str(path), media_type="image")])

    def submit(settings, callbacks):
        assert not any(key.startswith("_midom_") for key in settings)
        assert settings["custom_settings"]["self_correction"] == "Disabled"
        assert split(settings["prompt"], settings["multi_prompts_gen_type"]) == [BRIEF]
        submitted.append(copy.deepcopy(settings))
        return types.SimpleNamespace(result=lambda: result)

    session = types.SimpleNamespace(_root=tmp_path, _ensure_runtime=lambda: types.SimpleNamespace(module=runtime),
                                    submit_task=submit)
    plugin._get_generation_session = lambda: session
    plugin._callbacks_for_job = lambda *args: None
    plugin._ensure_job_flow_enabled = lambda: None
    plugin._reset_idle_backoff_for_active_use = lambda *args, **kwargs: None
    plugin._wait_for_wangp_result = lambda connection, job_id, handle, callbacks: handle.result()
    plugin._capture_qwen_multi_angle_runtime_diagnostics = lambda *args, **kwargs: None
    plugin._capture_qwen21_native_rgba_runtime_diagnostics = lambda *args, **kwargs: None
    updates, uploads = [], []
    plugin._post_job_update = lambda connection, job_id, status, payload: updates.append((status, copy.deepcopy(payload)))

    def upload(url, **kwargs):
        name, reader, mime = kwargs["files"]["file"]
        data = reader.read()
        assert hashlib.sha256(data).hexdigest() == kwargs["data"]["sha256"]
        with Image.open(io.BytesIO(data)) as image:
            assert image.size == (1280, 720) and image.format == fmt and image.mode == "RGB"
        assert mime == {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}[fmt]
        assert name.endswith({"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}[fmt])
        uploads.append(kwargs["data"])
        return types.SimpleNamespace(status_code=200, json=lambda: {"artifact_id": 12, "file_id": 34, "artifact_index": 0})

    monkeypatch.setattr(module.requests, "post", upload)
    plugin._run_job(connection, json.loads(json.dumps(job)))
    assert config == prior_config and definition == {"vae_block_size": 32}
    return updates, uploads, submitted


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_multiline_fg_through_native_parser_upload_and_completion(bridge, tmp_path, monkeypatch, profile, fmt):
    updates, uploads, submitted = run_image(bridge, tmp_path, monkeypatch, profile, fmt)
    terminal = [(status, payload) for status, payload in updates if status in {"complete", "fail"}]
    assert terminal[0][0] == "complete", terminal
    assert len(terminal) == len(uploads) == len(submitted) == 1
    completion = terminal[0][1]
    metadata = completion["generation_metadata"]
    assert completion["model_id"] == MODEL
    assert metadata["accelerator_profile_id"] == profile
    assert metadata["num_inference_steps"] == {"standard": 50, PROFILES[1]: 8, PROFILES[2]: 4}[profile]
    assert metadata["self_correction"] == "Disabled" and metadata["prompt_processing_mode"] == "FG"
    assert metadata["output_validation"][0]["final_sha256"] == uploads[0]["sha256"]


@pytest.mark.parametrize("outcome", ["extra", "cancelled", "error"])
def test_extra_outputs_and_execution_failures_cannot_complete(bridge, tmp_path, monkeypatch, outcome):
    updates, uploads, submitted = run_image(bridge, tmp_path, monkeypatch, outcome=outcome)
    assert submitted and not uploads
    terminal = [(status, payload) for status, payload in updates if status in {"complete", "fail"}]
    assert len(terminal) == 1 and terminal[0][0] == "fail"
    if outcome == "extra":
        assert "2 distinct image outputs" in terminal[0][1]["message"]


def test_multiline_multi_output_is_an_explicit_manifest_not_paragraph_splitting(bridge):
    _, plugin, connection = bridge
    job = claim()
    job["output"]["count"] = 4
    settings = plugin._validate_job(job, connection)
    plugin._capture_qwen_multi_angle_runtime_diagnostics = lambda *args, **kwargs: None
    plugin._capture_qwen21_native_rgba_runtime_diagnostics = lambda *args, **kwargs: None
    calls = []
    session = types.SimpleNamespace(
        _ensure_runtime=lambda: types.SimpleNamespace(module=types.SimpleNamespace()),
        submit_manifest=lambda tasks, callbacks: calls.extend(tasks))
    plugin._submit_wangp_job(session, settings, 4, None)
    assert len(calls) == 4
    assert [task["seed"] for task in calls] == [42, 43, 44, 45]
    assert all(task["prompt"] == BRIEF and task["multi_prompts_gen_type"] == "FG" for task in calls)
    assert all(task["batch_size"] == task["repeat_generation"] == 1 for task in calls)


def test_reference_lettering_edit_does_not_request_native_self_review(bridge):
    _, plugin, connection = bridge
    job = claim(mode="use_reference_images", references=1)
    job["generation"]["image_task"] = "edit"
    job["prompt"] = 'Fix the lettering in the reference to read "DENVER CREATES".'
    settings = plugin._validate_job(job, connection)
    assert settings["prompt"] == job["prompt"]
    assert settings["custom_settings"]["self_correction"] == "Disabled"
