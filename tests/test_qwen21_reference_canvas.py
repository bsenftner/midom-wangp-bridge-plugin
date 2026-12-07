"""Actual native reference sizing with real Pillow images; no GPU inference."""

import ast
import copy
import hashlib
import io
import os
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

from test_qwen21_native_rgba_qualification import connection, load_plugin_module, plugin_instance, rgba_job
from test_qwen21_visual_variation_qualification import variation_job


@pytest.fixture
def native_preprocess(monkeypatch):
    root = Path(os.environ.get("WAN2GP_ROOT", Path(__file__).resolve().parents[3]))
    if not (root / "wgp.py").is_file():
        pytest.skip("Set WAN2GP_ROOT to exercise native reference preprocessing")
    utils_path = root / "shared/utils/utils.py"
    tree = ast.parse(utils_path.read_text())
    names = {"calculate_new_dimensions", "resize_and_remove_background"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"Image": Image}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(utils_path), "exec"), namespace)
    wgp_path = root / "wgp.py"
    tree = ast.parse(wgp_path.read_text())
    generate = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "generate_media")
    blocks = [node for node in ast.walk(generate) if isinstance(node, ast.If)
              and ast.unparse(node.test) == "window_no == 1 and image_refs is not None and (len(image_refs) > 0)"]
    assert len(blocks) == 1
    code = compile(ast.Module(body=[copy.deepcopy(blocks[0])], type_ignores=[]), str(wgp_path), "exec")
    native_call = next(node for node in ast.walk(generate) if isinstance(node, ast.Call)
                       and isinstance(node.func, ast.Name) and node.func.id == "call_with_default_device"
                       and any(keyword.arg == "input_ref_images" for keyword in node.keywords))
    geometry = {keyword.arg: compile(ast.Expression(keyword.value), str(wgp_path), "eval")
                for keyword in native_call.keywords if keyword.arg in {"height", "width", "input_ref_images"}}
    utils = types.ModuleType("shared.utils.utils")
    utils.get_outpainting_full_area_dimensions = lambda *args: pytest.fail("Unexpected outpaint")
    monkeypatch.setitem(sys.modules, utils.__name__, utils)

    def crop(image, width, height):
        assert image.size == (width, height), "Prepared reference must not need native cropping"
        return image

    def run(paths, size, fit=0):
        with_images = []
        for path in paths:
            with Image.open(path) as image:
                with_images.append(image.copy())
        width, height = size
        values = dict(namespace, image_refs=with_images, window_no=1, repeat_no=1,
                      sample_fit_canvas=fit, fit_canvas=fit, fit_crop=fit == 2,
                      nb_frames_positions=0, video_prompt_type="KI", height=height, width=width,
                      image_size=(height, width), default_image_size=(height, width),
                      model_def={"fit_into_canvas_image_refs": 0}, outpainting_dims=None,
                      video_guide_outpainting_ratio="", outpainting_quantize_margins=0,
                      remove_background_images_ref=0, any_background_ref=1, block_size=32,
                      parse_guide_inpaint_color=lambda color: color, rescale_and_crop=crop, refresh_preview={})
        exec(code, values)
        return {name: eval(expression, values) for name, expression in geometry.items()}

    return run


def job_for(route, delivery):
    if route == "rgba":
        job = rgba_job("edit", "primary_image_edit", 1, resolution=delivery)
    else:
        job = variation_job("character_asset", count=1)
        job["output"].update(width=delivery[0], height=delivery[1])
    job["output"]["count"] = 1
    return job


def reference(path, size):
    image = Image.new("RGB", size, "navy")
    image.paste("red", (0, 0, size[0] // 4, size[1] // 4))
    image.paste("lime", (3 * size[0] // 4, 3 * size[1] // 4, *size))
    image.save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply_reference(plugin, job, source, digest):
    settings = plugin._validate_image_job(job, job["job_id"])
    descriptor = job["inputs"][0]
    plugin._apply_inputs_to_settings(settings, [{
        **descriptor, "path": str(source), "sha256": digest,
    }], job)
    return settings


@pytest.mark.parametrize("route", ["rgba", "variation"])
@pytest.mark.parametrize("fit", [0, 1])
def test_unprepared_native_ki_reproduces_live_orientation_failure(native_preprocess, tmp_path, route, fit):
    module = load_plugin_module()
    plugin = plugin_instance(module)
    settings = plugin._validate_image_job(job_for(route, (720, 1280)), 1214)
    source = tmp_path / "source.png"
    reference(source, (1280, 720))
    actual = native_preprocess([source], plugin._parse_resolution_size(settings["resolution"]), fit)
    assert (actual["width"], actual["height"]) == (1280, 736 if fit == 0 else 704)


@pytest.mark.parametrize("route", ["rgba", "variation"])
@pytest.mark.parametrize("fit", [0, 1, 2])
@pytest.mark.parametrize("source_size,delivery", [
    ((1280, 720), (720, 1280)),
    ((720, 1280), (1280, 720)),
    ((1280, 720), (1280, 720)),
    ((720, 1280), (720, 1280)),
])
def test_claim_native_sizing_rgba_upload_completion(native_preprocess, tmp_path, monkeypatch,
                                                   route, fit, source_size, delivery):
    module = load_plugin_module()
    plugin = plugin_instance(module)
    logs = []
    plugin._log = lambda message, **kwargs: logs.append(message)
    job = job_for(route, delivery)
    source = tmp_path / "source.png"
    digest = reference(source, source_size)
    settings = apply_reference(plugin, job, source, digest)
    internal = plugin._parse_resolution_size(settings["resolution"])
    assert settings["video_prompt_type"] == "KI"
    assert settings["_midom_qwen21_reference_inputs"][0]["sha256"] == digest
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    with Image.open(settings["image_refs"][0]) as prepared:
        assert prepared.size == internal
        content = prepared.getbbox()
        assert content == (0, 0, *internal)
        with Image.open(source) as original:
            fitted = module.ImageOps.contain(original, internal, Image.Resampling.LANCZOS)
        left, top = (internal[0] - fitted.width) // 2, (internal[1] - fitted.height) // 2
        assert prepared.crop((left, top, left + fitted.width, top + fitted.height)).tobytes() == fitted.tobytes()
    native = native_preprocess(settings["image_refs"], internal, fit)
    assert (native["width"], native["height"]) == internal
    assert native["input_ref_images"][0].size == internal

    # Execute the ordinary worker path through submission, native sizing, and real upload validation.
    api = types.SimpleNamespace()
    uploaded = []
    updates = []
    native_path = tmp_path / "native-rgba.png"

    def submit(task, callbacks=None):
        measured = native_preprocess(task["image_refs"], internal, fit)
        assert (measured["width"], measured["height"]) == internal
        assert task["custom_settings"]["rgba"] == "Enabled"
        image = Image.new("RGBA", internal, (0, 0, 0, 0))
        image.paste((10, 80, 160, 255), (100, 100, internal[0] - 100, internal[1] - 100))
        image.save(native_path)
        return object()

    class Response:
        status_code = 200

        def json(self):
            return {"artifact_id": 31, "file_id": 32, "artifact_index": 0}

    def post(url, headers, data, files, timeout):
        with Image.open(io.BytesIO(files["file"][1].read())) as image:
            assert image.size == delivery
            assert image.mode == "RGBA" and image.format == "PNG"
            assert image.getchannel("A").getextrema() == (0, 255)
            uploaded.append(image.size)
        return Response()

    api.submit_task = submit
    plugin._validate_job = lambda *args: plugin._validate_image_job(job, job["job_id"])
    plugin._download_job_inputs = lambda *args: [{
        **job["inputs"][0], "path": str(source), "sha256": digest,
    }]
    plugin._get_generation_session = lambda: api
    plugin._capture_qwen21_native_rgba_runtime_diagnostics = lambda *args, **kwargs: None
    plugin._reset_idle_backoff_for_active_use = lambda *args, **kwargs: None
    plugin._wait_for_wangp_result = lambda *args: types.SimpleNamespace(
        success=True, cancelled=False, generated_files=[str(native_path)], errors=[])
    plugin._post_job_update = lambda conn, job_id, status, payload: updates.append((status, payload))
    monkeypatch.setattr(module.requests, "post", post)
    plugin._run_job(connection(module), job)
    terminal = [(status, payload) for status, payload in updates if status in {"complete", "fail"}]
    assert len(terminal) == 1 and terminal[0][0] == "complete", (terminal, logs)
    assert uploaded == [delivery]
    assert terminal[0][1]["artifacts"][0]["file_id"] == 32
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest


def test_already_aligned_reference_is_byte_unchanged(tmp_path):
    module = load_plugin_module()
    plugin = plugin_instance(module)
    source = tmp_path / "aligned.png"
    digest = reference(source, (736, 1280))
    assert plugin._prepare_qwen21_primary_reference_image(str(source), (736, 1280)) == str(source)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest


def test_reference_canvas_rejects_undeclared_dimensions(tmp_path):
    module = load_plugin_module()
    plugin = plugin_instance(module)
    with pytest.raises(ValueError, match="declared aligned canvas"):
        plugin._prepare_qwen21_primary_reference_image(str(tmp_path / "missing.png"), (4096, 4096))


def test_preparation_preserves_supporting_reference_order_and_hashes(tmp_path):
    module = load_plugin_module()
    plugin = plugin_instance(module)
    job = variation_job("character_asset", count=1, supporting_purposes=("wardrobe", "accessory"),
                        background_policy="keep_all")
    settings = plugin._validate_image_job(job, job["job_id"])
    downloaded = []
    for descriptor, size in zip(job["inputs"], ((720, 1280), (1280, 720), (500, 500))):
        path = tmp_path / (str(descriptor["input_id"]) + ".png")
        downloaded.append({**descriptor, "path": str(path), "sha256": reference(path, size)})
    plugin._apply_inputs_to_settings(settings, list(reversed(downloaded)), job)
    assert settings["image_refs"][1:] == [item["path"] for item in downloaded[1:]]
    assert settings["image_refs"][0] != downloaded[0]["path"]
    assert [item["sha256"] for item in settings["_midom_qwen21_reference_inputs"]] == [
        item["sha256"] for item in downloaded]
    for item in downloaded:
        assert hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() == item["sha256"]


@pytest.mark.parametrize("orientation", [3, 6])
def test_exif_orientation_is_applied_without_modifying_source(tmp_path, orientation):
    module = load_plugin_module()
    plugin = plugin_instance(module)
    source = tmp_path / "oriented.jpg"
    image = Image.new("RGB", (736, 1280), "blue")
    exif = image.getexif()
    exif[274] = orientation
    image.save(source, exif=exif)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    result = plugin._prepare_qwen21_primary_reference_image(str(source), (736, 1280))
    assert result != str(source)
    with Image.open(result) as prepared:
        assert prepared.size == (736, 1280)
        assert prepared.getexif().get(274, 1) == 1
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
