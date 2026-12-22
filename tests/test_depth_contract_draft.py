"""Offline draft comparison only. No model, service or worker registration."""
import base64
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import zlib

import numpy as np
from PIL import Image, ImageCms, features
import pytest

from sensenova_self_correction_draft import depth, envelope_error, wire_bytes
from test_sensenova_prompt_limit import load_plugin_module


def unique(pairs):
    assert len(dict(pairs)) == len(pairs)
    return dict(pairs)


def invalid_constant(value):
    raise ValueError(value)


fixtures = Path(__file__).parent / "fixtures"
raw = (fixtures / "image_depth_estimation_v1_draft2.json").read_bytes()
draft = json.loads(raw, object_pairs_hook=unique, parse_constant=invalid_constant)
claim = draft["claim"]
candidate = draft["candidate"]
meta = draft["completion"]["processing_metadata"]
cap, = draft["capabilities"]["media_processing"]
limits = cap["limits"]["image_depth_estimation"]
profile, = limits["profiles"]
source, = claim["inputs"]
artifact, = claim["output"]["artifacts"]
ref, = draft["completion"]["artifacts"]


def gray(data, pixels):
    assert len(data) == 4 * pixels
    a = np.frombuffer(data, dtype="<f4").astype(np.float64)
    assert np.isfinite(a).all() and (a > 0).all()
    p = np.reciprocal(np.maximum(a, 1e-6))
    if p.max() == p.min():
        return bytes([128]) * pixels
    return np.rint(255 * (p - p.min()) / np.ptp(p)).astype("u1").tobytes()


@pytest.mark.parametrize("vector", draft["mapping_only"])
def test_plane_mapping(vector):
    data = np.asarray(vector["samples"], dtype="<f4").tobytes()
    assert data.hex() == vector["hex"] and sha256(data).hexdigest() == vector["sha256"]
    assert gray(data, len(vector["samples"])) == bytes(vector["gray"])


@pytest.mark.parametrize("value", draft["invalid_sample_hex"])
def test_nonpositive_or_nonfinite(value):
    with pytest.raises(AssertionError):
        gray(bytes.fromhex(value), 1)


def upright(a, orientation):
    if orientation >= 5:
        a = a.swapaxes(0, 1)
    if orientation in (2, 3, 6, 7):
        a = a[:, ::-1]
    if orientation in (3, 4, 7, 8):
        a = a[::-1]
    return a


@pytest.mark.parametrize("code", range(1, 9))
def test_orientation(code):
    v = draft["orientation_only"]
    a = np.array([list(row) for row in v["encoded_rows"]])
    assert ["".join(row) for row in upright(a, code)] == v["upright_rows"][str(code)]


def test_bound_source_and_plane():
    v = draft["synthetic"]
    encoded = base64.b64decode(v["source_png_base64"], validate=True)
    proc = claim["processing"]
    assert len(encoded) == source["bytes"]
    assert sha256(encoded).hexdigest() == source["sha256"] == proc["input_sha256"]
    with Image.open(BytesIO(encoded)) as im:
        assert im.mode == "RGB" and im.format == "PNG" and im.n_frames == 1
        assert im.size == (proc["encoded_width"], proc["encoded_height"])
        assert im.getexif()[274] == proc["exif_orientation"] == 6
        rgb = upright(np.asarray(im), 6)
    assert rgb[[0, 0, -1, -1], [0, -1, 0, -1]].tolist() == v["upright_corners_rgb"]
    h, w, _ = rgb.shape
    assert (w, h) == (proc["width"], proc["height"]) == (384, 256)
    assert (meta["native_width"], meta["native_height"]) == (1008, 672)
    vector = draft["mapping_only"][v["plane_vector_index"]]
    data = bytes.fromhex(vector["hex"]) * v["repeat"]
    assert len(data) == artifact["bytes"] == w*h*4
    assert sha256(data).hexdigest() == ref["sha256"]
    samples = np.frombuffer(data, dtype="<f4")
    assert (samples.min(), samples.max()) == (meta["depth_min"], meta["depth_max"])
    pixels = gray(data, w*h)
    assert pixels == bytes(vector["gray"]) * v["repeat"]
    preview = BytesIO()
    Image.frombytes("L", (w, h), pixels).save(preview, format="PNG")
    with Image.open(preview) as decoded:
        assert decoded.mode == "L" and not decoded.getexif()
        assert sha256(decoded.tobytes()).hexdigest() == v["preview_gray8_sha256"]
    for malformed in (data[:-1], data + b"x"):
        with pytest.raises(AssertionError):
            gray(malformed, w*h)


def test_mirror_and_wire_delta():
    first = (fixtures / "image_depth_estimation_v1_draft.json").read_bytes()
    assert sha256(first).hexdigest() == "06dabfbae4e7b389b6493b9b242ed1368d17aef5a1cd5d17bee7e80467542b15"
    assert sha256(raw).hexdigest() == "ab0aea6239c3b3d857746d80b076db9a25373bedc2e30c655c96effb6cf6e185"
    previous = json.loads(first)
    previous["candidate"]["jobtype_name"] = "storyboard_ffmpeg_processing"
    previous["capabilities"]["media_processing"][0].update(
        supported=True, detected=True, display_name=claim["model_label"])
    for key in ("request", "capabilities", "candidate", "claim_request", "claim",
                "progress", "upload", "receipt", "completion"):
        assert canonical(previous[key]) == canonical(draft[key])
    assert "process_res_method" not in claim["processing"]
    assert meta["warnings"] == []


def test_discovery_and_selection():
    assert draft["claim_request"] == {"capabilities_revision": 1}
    assert draft["progress"] == {"phase": "inference", "status": "running", "progress": 35}
    op = draft["request"]["operation"]
    assert cap["supported_operations"] == [op] == ["estimate_image_depth"]
    contract = cap["contracts"][op]
    assert contract["input_roles"] == [source["kind"]] == [source["role"]] == ["source_image"]
    assert contract["required_output_roles"] == [artifact["role"]] == ["depth_data"]
    assert contract["output_mime_types_by_role"] == {"depth_data": ["application/octet-stream"]}
    assert source["mime_type"] in contract["input_mime_types"]
    summary = candidate["summary"]
    for k in ("family", "media_type", "processing_task", "processor_id"):
        assert cap[k] == candidate[k] == summary[k] == claim[k]
    assert candidate["job_id"] == claim["job_id"] == ref["job_id"]
    assert claim["target"] == {k: candidate[k] for k in ("org_id", "project_id", "requested_by_user_id")}
    assert claim["generation"] == {} and not {"prompt", "negative_prompt", "seed"} & claim.keys()
    assert claim["backend"] == candidate["backend"] == draft["completion"]["backend"] == "wangp"
    assert claim["model_id"] == candidate["model_id"] == draft["completion"]["model_id"] == cap["processor_id"]
    proc = claim["processing"]
    assert proc["operation_type"] == op and proc["contract_version"] == contract["contract_version"]
    assert draft["request"]["input"].items() <= proc.items()
    assert profile.items() <= meta.items() and proc.items() <= meta.items()
    for key in ("operation_type", "contract_version", "profile_id", "recipe_version"):
        assert summary[key] == proc[key]
    for key in ("quantity", "polarity", "layout", "resize", "format"):
        assert limits[key] == meta[key]
    assert claim["limits"] == {k: v for k, v in limits.items() if type(v) is int}
    assert candidate["worker_id"] == meta["worker_id"]
    assert source["version"] == proc["source_version"]
    assert source["input_id"] == source["dbfileid"] == proc["source_dbfileid"]
    assert source["download_url"] == "/b1/media-workers/{}/jobs/{}/inputs/{}".format(
        candidate["worker_id"], claim["job_id"], source["input_id"])
    assert summary["source_image_count"] == len(claim["inputs"]) == 1
    assert summary["input_bytes"] == source["bytes"] and summary["input_mime_type"] == source["mime_type"]
    assert summary["output_count"] == claim["output"]["count"] == 1
    for key in ("width", "height", "format", "mime_type", "role", "bytes"):
        assert summary["output_" + key] == artifact[key]
    for key in ("width", "height", "format"):
        assert claim["output"][key] == artifact[key] == meta[key]


def test_private_upload():
    assert draft["upload"] == {"file_field": "file", "form": {
        "artifact_index": "0", "role": "depth_data", "mime_type": "application/octet-stream",
        "filename": "depth.f32le", "sha256": ref["sha256"]}}
    assert set(ref) == {"artifact_id", "job_id", "artifact_index", "role", "sha256"}
    assert type(ref["artifact_id"]) is int and ref["artifact_id"] > 0
    assert type(ref["artifact_index"]) is int and ref["artifact_index"] == 0
    assert artifact["role"] == ref["role"] == "depth_data"
    assert artifact["artifact_index"] == 0 and artifact["mime_type"] == "application/octet-stream"
    expected = dict(artifact, **ref, ok=True, result="accepted")
    assert wire_bytes(dict(sorted(expected.items()))) == wire_bytes(dict(sorted(draft["receipt"].items())))
    assert "file_id" not in expected
    assert envelope_error({}, meta) is None
    print("metadata", len(wire_bytes(meta)), depth(meta))


def test_mock_pairing_envelope():
    # Mock availability, not the individual processing serializers.
    plugin = load_plugin_module().AwsWorkerBridgePlugin()
    plugin._log = lambda *a, **k: None
    plugin._ffmpeg_processing_probe = lambda: dict(
        ffmpeg_available=True, ffprobe_available=True, quicktime_demux_available=True)
    plugin._find_lora_relative_path = lambda folder, name: None if "multiple-angles" in name else name
    plugin._flashvsr_image_processing_runtime = lambda *args: {}
    plugin._matanyone_v2_alpha_matte_runtime = lambda: {}
    plugin._sam_click_seed_mask_runtime = lambda: {}
    plugin._audio_output_mime_types = lambda: ["audio/wav", "audio/mpeg"]
    plugin._seedvc_speech_available = lambda: True
    plugin._depth_capability = lambda: deepcopy(cap)
    report = plugin._capabilities()
    entries = report["media_processing"]
    assert any(e["processor_id"] == cap["processor_id"] for e in entries)
    assert entries.count(cap) == 1
    assert 8 <= len(entries) <= 64
    assert len(report["models"]) <= 256
    assert envelope_error(report, None, capabilities=True) is None
    print("mock report", len(entries), len(wire_bytes(report)), depth(report))


def test_native_inverse_resize_cpu():
    path = Path(__file__).resolve().parents[3] / "preprocessing/depth_anything_v3/depth.py"
    if not path.is_file():
        pytest.skip("Requires a WanGP checkout")
    pytest.importorskip("torch")
    resize = runpy.run_path(str(path))["_resize_2d"]
    case = draft["resize_only"]
    src = np.array([case["source_rows"]], dtype=np.float32)
    # Half-pixel centers; outer rows and columns clamp to the border.
    expected = np.array([[[1, 8/7, 8/5, 2], [8/5, 64/35, 64/25, 16/5],
                          [4, 32/7, 32/5, 8]]], dtype=np.float32)
    result = resize(src, case["target_height"], case["target_width"], inverse=True)
    assert result.dtype == src.dtype and np.array_equal(result, expected)
    assert result.astype("<f4").tobytes().hex() == case["expected_f32le_hex"]
    assert np.array_equal(resize(src, 2, 2, inverse=True), src)


def canonical(obj):
    # Unlike Python container equality this distinguishes false, 0, and 0.0.
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))


def mutated(section, case):
    payload = deepcopy(draft[section])
    parent = payload
    *parts, field = case["path"].split("/")[1:]
    for part in parts:
        parent = parent[int(part)] if isinstance(parent, list) else parent[part]
    assert case["op"] in ("add", "replace", "remove")
    assert (field not in parent) == (case["op"] == "add")
    if case["op"] == "remove":
        del parent[field]
    else:
        parent[field] = case["value"]
    return payload


def receipt_matches(value, replay=False):
    expected = dict(artifact, job_id=claim["job_id"], ok=True,
                    result="already_accepted" if replay else "accepted",
                    artifact_id=ref["artifact_id"], sha256=draft["upload"]["form"]["sha256"])
    return canonical(value) == canonical(expected)


@pytest.mark.parametrize("case", draft["receipt_rejections"])
def test_receipt_rejections(case):
    assert not receipt_matches(mutated("receipt", case))


def replay_outcome(payload):
    # Classify this fixture's mutations only, not a production schema.
    for section, template in [(payload, draft["completion"]),
                              (payload["artifacts"][0], ref),
                              (payload["processing_metadata"], meta)]:
        if section.keys() != template.keys() or any(
                type(section[k]) is not type(template[k]) for k in template):
            return "malformed"
    if payload["processing_metadata"]["warnings"] != []:
        return "malformed"
    return 200 if canonical(payload) == canonical(draft["completion"]) else 409


def test_replay_identity():
    assert receipt_matches(draft["receipt"])
    assert receipt_matches(draft["receipt_replay"], replay=True)
    assert not receipt_matches(dict(draft["receipt_replay"], artifact_id=457), replay=True)
    expected = dict(ok=True, status="succeeded", result=dict(job_id=claim["job_id"], artifacts=[ref]))
    assert canonical(draft["completion_ack"]) == canonical(expected)
    assert canonical(draft["completion_replay_ack"]) == canonical(dict(expected, idempotent_replay=True))
    assert replay_outcome(json.loads(canonical(draft["completion"]))) == 200


@pytest.mark.parametrize("case", draft["completion_rejections"] + draft["completion_conflicts"])
def test_completion_mutations(case):
    assert replay_outcome(mutated("completion", case)) == case.get("status", "malformed")


def grid(w, h, caps):
    small, large = sorted((w, h))
    if (small < caps["min_side"] or large > caps["max_side"] or
            large > small*caps["max_aspect_ratio"] or w*h > caps["max_pixels"]):
        return None
    ratio = profile["process_res"] / large
    result = []
    for side in (w, h):
        whole, remainder = divmod(round(side*ratio), 14)
        result.append(14 * (whole + int(remainder >= 7)))
    if result[0]*result[1] > caps["max_native_pixels"]:
        return None
    return result


@pytest.mark.parametrize("case", draft["geometry_cases"])
def test_geometry(case):
    assert grid(case["width"], case["height"], limits) == case["expected_grid"]


@pytest.mark.parametrize("case", draft["boundary_cases"])
def test_individual_bound(case):
    caps = dict(input_bytes=limits["max_input_bytes"], plane_bytes=limits["max_artifact_bytes"],
                native_pixels=limits["max_native_pixels"], preview_bytes=8 << 20, icc_bytes=1 << 20)
    assert (case["value"] <= caps[case["field"]]) is case["allowed"]


@pytest.mark.parametrize("lower", draft["lower_worker_caps"])
def test_effective_limits(lower):
    s = candidate["summary"]

    def eligible(caps):
        w, h = s["output_width"], s["output_height"]
        return (s["input_bytes"] <= caps["max_input_bytes"] and
                4*w*h == s["output_bytes"] <= caps["max_artifact_bytes"] and
                grid(w, h, caps) == [meta["native_width"], meta["native_height"]])

    assert eligible(limits) and not eligible({**limits, **lower})


def png_profile(data):
    # Inspect the supplied vectors before Pillow can omit rejected metadata.
    with BytesIO(data) as stream:
        assert stream.read(8) == b"\x89PNG\r\n\x1a\n"
        while stream.tell() < len(data):
            length = int.from_bytes(stream.read(4), "big")
            tag = stream.read(4)
            body = stream.read(length)
            assert zlib.crc32(tag + body) == int.from_bytes(stream.read(4), "big")
            if tag == b"iCCP":
                compressed = body.split(b"\0", 1)[1]
                assert compressed[0] == 0
                decoder = zlib.decompressobj()
                icc = decoder.decompress(compressed[1:], (1 << 20) + 1)
                if len(icc) > 1 << 20:
                    raise ValueError("icc_too_large")
                assert decoder.eof and not decoder.unused_data
                return icc


def decode_color(data, orientation):
    icc = png_profile(data)
    with Image.open(BytesIO(data)) as image:
        assert image.size == (256, 256) and image.getexif().get(274, 1) == orientation
        assert image.info.get("icc_profile") == icc
        if icc is not None and image.mode == "L":
            raise ValueError("tagged_grayscale")
        rgba = np.asarray(image.convert("RGBA"))
        if np.any(rgba[..., 3] != 255):
            raise ValueError("nonopaque")
        rgb = upright(rgba[..., :3], orientation)
        if icc is None:
            return rgb
        try:
            transform = ImageCms.buildTransformFromOpenProfiles(
                ImageCms.getOpenProfile(BytesIO(icc)), ImageCms.createProfile("sRGB"),
                "RGB", "RGB", renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC, flags=0)
        except (ImageCms.PyCMSError, OSError) as error:
            raise ValueError("invalid_icc") from error
        return np.asarray(ImageCms.applyTransform(Image.fromarray(rgb), transform))


@pytest.mark.parametrize("case", draft["color_cases"], ids=lambda c: c["case"])
def test_color(case):
    data = base64.b64decode(case["png_base64"], validate=True)
    assert sha256(data).hexdigest() == case["sha256"]
    if "reject" in case:
        with pytest.raises(ValueError, match="^" + case["reject"] + "$"):
            decode_color(data, case["exif_orientation"])
        return
    rgb = decode_color(data, case["exif_orientation"])
    assert rgb[[0, 0, -1, -1], [0, -1, 0, -1]].tolist() == case["upright_corners_rgb"]
    assert sha256(rgb.tobytes()).hexdigest() == case["upright_rgb_sha256"]
    print(case["case"], "LittleCMS", features.version("littlecms2"))
