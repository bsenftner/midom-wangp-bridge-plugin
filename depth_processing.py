"""Still-image depth v1. No downloads, preference changes or preview encoding."""
import hashlib
import io
import json
import os
import re
import time
import zlib
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4

TASK = "image_depth_estimation"
PROCESSOR = "wangp_depth_estimator"
OP = "estimate_image_depth"
LABEL = "Depth Anything V3 Metric Large BF16"
MIME = "application/octet-stream"
TYPES = ("image/png", "image/jpeg", "image/webp")
LIMITS = dict(max_inputs=1, max_outputs=1, max_input_bytes=16 << 20, min_side=256,
              max_side=4096, max_pixels=4194304, max_aspect_ratio=3,
              max_native_pixels=1048576, max_artifact_bytes=16 << 20)
PLANE = dict(format="depth_f32le_v1", quantity="uncalibrated_depth", polarity="near_smaller",
             layout="row_major_top_left", resize="inverse_bilinear_f64_v1")
PROFILE = dict(profile_id="depth_anything_v3_metric_large", recipe_version="depth_v3_metric_large_bf16_1008_v1",
               native_model="da3metric-large", precision="bf16", process_res=1008, checkpoint_bytes=668391836,
               checkpoint_sha256="6ca240cd2ca82d77d8ccc64446199944244f111204acd178ab798e398d53439f")
ROUTE = dict(family="media_processing", media_type="image", processing_task=TASK, processor_id=PROCESSOR)
MODEL = dict(**ROUTE, backend="wangp", model_id=PROCESSOR)
RECIPE = dict(operation_type=OP, contract_version="image_depth_estimation_v1",
              profile_id=PROFILE["profile_id"], recipe_version=PROFILE["recipe_version"])


def require(condition, message="Invalid depth job"):
    if not condition:
        raise ValueError(message)


def positive(n):
    require(type(n) is int and n > 0)
    return n


def exact(actual, expected):
    # JSON booleans and floats must not compare equal to integer identifiers.
    require(json.dumps(actual, sort_keys=True, allow_nan=False) ==
            json.dumps(expected, sort_keys=True, allow_nan=False), "Depth contract mismatch")


def parse(raw):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "Duplicate JSON field")
        return result
    value = json.loads(raw, object_pairs_hook=unique)
    json.dumps(value, allow_nan=False)
    return value


def report_fits(report):
    def fits(value, level):
        if level > 10:
            return False
        if isinstance(value, dict):
            return all(len(k) <= 4096 and fits(v, level + 1) for k, v in value.items())
        if isinstance(value, (list, tuple)):
            return all(fits(v, level + 1) for v in value)
        return not isinstance(value, str) or len(value) <= 4096

    return (len(report["media_processing"]) <= 64 and len(report["models"]) <= 256
            and fits(report, 1) and len(json.dumps(report, allow_nan=False).encode()) <= 256 << 10)


def capability():
    contract = dict(contract_version=RECIPE["contract_version"], input_roles=["source_image"],
                    required_output_roles=["depth_data"], input_mime_types=list(TYPES),
                    output_mime_types_by_role={"depth_data": [MIME]})
    return dict(**ROUTE, supported_operations=[OP], contracts={OP: contract},
                limits={TASK: dict(**LIMITS, **PLANE, profiles=[PROFILE.copy()])},
                display_name=LABEL, supported=True, detected=True)


def grid(w, h, limits):
    small, large = sorted((positive(w), positive(h)))
    require(small >= limits["min_side"] and large <= limits["max_side"] and
            large <= small * limits["max_aspect_ratio"] and w*h <= limits["max_pixels"]
            and 4*w*h <= limits["max_artifact_bytes"], "Depth canvas exceeds limits")
    scale = PROFILE["process_res"] / large
    nw, nh = (14 * ((round(side * scale) + 7) // 14) for side in (w, h))
    require(nw*nh <= limits["max_native_pixels"], "Depth native grid exceeds limits")
    return nw, nh


def validate_candidate(candidate, worker, target, caps):
    require(caps is not None, "Depth execution is not qualified")
    limits = {k: positive(caps["limits"][TASK][k]) for k in LIMITS}
    for key, n in limits.items():
        require(n >= LIMITS[key] if key == "min_side" else n <= LIMITS[key])
    expected = capability()
    expected["limits"][TASK].update(limits)
    exact(caps, expected)
    s = candidate["summary"]
    w, h = s["output_width"], s["output_height"]
    grid(w, h, limits)
    require(s["input_mime_type"] in TYPES and positive(s["input_bytes"]) <= limits["max_input_bytes"])
    exact(s, dict(**ROUTE, **RECIPE, source_image_count=1, input_mime_type=s["input_mime_type"],
                  input_bytes=s["input_bytes"], output_count=1, output_format=PLANE["format"],
                  output_width=w, output_height=h, output_bytes=4*w*h, output_role="depth_data",
                  output_mime_type=MIME))
    require(all(positive(v) for v in target.values()))
    require(all(isinstance(candidate[k], str) and candidate[k] for k in ("created_at", "machine_name", "model_label")))
    require(type(candidate["priority"]) is int)
    exact(candidate, dict(**MODEL, **target, job_id=positive(candidate["job_id"]), worker_id=positive(worker),
                          summary=s, jobtype_name="storyboard_ffmpeg_processing",
                          **{k: candidate[k] for k in ("model_label", "machine_name", "created_at", "priority")}))
    return limits


def validate_claim(job, candidate, worker, target, caps):
    limits = validate_candidate(candidate, worker, target, caps)
    s, p = candidate["summary"], job["processing"]
    w, h = s["output_width"], s["output_height"]
    require(isinstance(job["limits"], dict) and job["limits"].keys() == LIMITS.keys())
    for key, n in job["limits"].items():
        combine = max if key == "min_side" else min
        limits[key] = combine(limits[key], positive(n))
    require(s["input_bytes"] <= limits["max_input_bytes"])
    grid(w, h, limits)
    orientation = positive(p["exif_orientation"])
    require(orientation <= 8)
    ew, eh = (h, w) if orientation >= 5 else (w, h)
    source = positive(p["source_dbfileid"])
    version = positive(p["source_version"])
    digest = p["input_sha256"]
    require(re.fullmatch("[0-9a-f]{64}", digest))
    exact(p, dict(**RECIPE, source_dbfileid=source, source_version=version, input_sha256=digest,
                  encoded_width=ew, encoded_height=eh, exif_orientation=orientation, width=w, height=h))
    jid = candidate["job_id"]
    name = job["inputs"][0]["filename"]
    require(isinstance(name, str) and name and isinstance(job["model_label"], str))
    item = dict(input_id=source, dbfileid=source, version=version, kind="source_image", role="source_image",
                filename=name, mime_type=s["input_mime_type"], bytes=s["input_bytes"], sha256=digest,
                download_url=f"/b1/media-workers/{worker}/jobs/{jid}/inputs/{source}")
    shape = dict(format=PLANE["format"], width=w, height=h)
    artifact = dict(**shape, artifact_index=0, role="depth_data", mime_type=MIME, bytes=w*h*4)
    exact(job, dict(**MODEL, model_label=job["model_label"], job_id=jid, target=target, generation={},
                    lease_expires_at=job["lease_expires_at"], processing=p, inputs=[item], limits=job["limits"],
                    output=dict(**shape, count=1, artifacts=[artifact])))
    expiry = datetime.fromisoformat(job["lease_expires_at"].replace("Z", "+00:00"))
    require(expiry.tzinfo is not None)
    return expiry


def upload_form(data):
    return dict(artifact_index="0", role="depth_data", mime_type=MIME, filename="depth.f32le",
                sha256=hashlib.sha256(data).hexdigest())


def completion(job, receipt, digest, metadata):
    ref = dict(job_id=job["job_id"], artifact_id=positive(receipt["artifact_id"]),
               artifact_index=0, role="depth_data", sha256=digest)
    require(receipt["result"] in ("accepted", "already_accepted"))
    exact(receipt, {**job["output"]["artifacts"][0], **ref, "ok": True, "result": receipt["result"]})
    return dict(backend="wangp", model_id=PROCESSOR, artifacts=[ref], processing_metadata=metadata)


def check_ack(payload, ack):
    refs = payload["artifacts"]
    expected = dict(ok=True, status="succeeded", result=dict(job_id=refs[0]["job_id"], artifacts=refs))
    if "idempotent_replay" in ack:
        expected["idempotent_replay"] = True
    exact(ack, expected)


ICC_LIMIT = 1 << 20


def _png_profile(data):
    # Pillow can silently discard invalid or oversized metadata.
    offset, profile, tags = 8, None, set()
    while offset < len(data):
        length = int.from_bytes(data[offset:offset+4], "big")
        tag = data[offset+4:offset+8]
        end = offset + 8 + length
        require(end + 4 <= len(data) and zlib.crc32(data[offset+4:end]) ==
                int.from_bytes(data[end:end+4], "big"), "Corrupt PNG")
        require(tag not in (b"acTL", b"cICP", b"mDCV", b"cLLI"))
        if tag in (b"iCCP", b"sRGB", b"eXIf", b"tRNS", b"IHDR"):
            require(tag not in tags)
            tags.add(tag)
        if tag == b"IHDR":
            require(data[offset+16] == 8 or data[offset+17] == 3, "Unsupported PNG precision")
        if tag == b"iCCP":
            name, _, body = data[offset+8:end].partition(b"\0")
            require(0 < len(name) <= 79 and body.startswith(b"\0"), "Invalid ICC tag")
            decoder = zlib.decompressobj()
            profile = decoder.decompress(body[1:], ICC_LIMIT + 1)
            require(profile and len(profile) <= ICC_LIMIT and decoder.eof and not decoder.unused_data,
                    "Invalid or oversized ICC profile")
        offset = end + 4
        if tag == b"IEND":
            break
    require(offset == len(data) and tag == b"IEND" and not (profile and b"sRGB" in tags))
    return profile


def decode(data, job):
    from PIL import Image, ImageCms, ImageOps
    p, item = job["processing"], job["inputs"][0]
    require(len(data) == item["bytes"] and hashlib.sha256(data).hexdigest() == p["input_sha256"],
            "Depth source changed")
    png = item["mime_type"] == "image/png"
    profile = _png_profile(data) if png else None
    with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as src:
        require(src.get_format_mimetype() == item["mime_type"] and getattr(src, "n_frames", 1) == 1)
        require(src.size == (p["encoded_width"], p["encoded_height"]))
        require(src.mode in ("RGB", "RGBA", "L", "LA", "P") and getattr(src, "bits", 8) == 8)
        icc = src.info.get("icc_profile")
        if png:
            require(icc == profile)
        if "icc_profile" in src.info:
            require(icc and len(icc) <= ICC_LIMIT and src.mode in ("RGB", "RGBA"), "Invalid ICC input")
        src.load()
        exact(src.getexif().get(274, 1), p["exif_orientation"])
        require(src.convert("RGBA").getchannel("A").getextrema() == (255, 255), "Nonopaque depth source")
        rgb = ImageOps.exif_transpose(src).convert("RGB")
        require(rgb.size == (p["width"], p["height"]))
        if icc:
            rgb = ImageCms.profileToProfile(rgb, ImageCms.getOpenProfile(io.BytesIO(icc)),
                                            ImageCms.createProfile("sRGB"), outputMode="RGB",
                                            renderingIntent=1, flags=0)
        rgb.info.clear()
        return rgb


def reply(response):
    require(response.status_code == 200, "Missing depth acknowledgement")
    body = bytearray()
    for chunk in response.iter_content(8192):
        require(len(body) + len(chunk) <= 32768, "Oversized depth acknowledgement")
        body.extend(chunk)
    return parse(body)


def preflight():
    import torch
    from PIL import features
    from preprocessing.depth_anything_v3 import api, depth
    require(features.check("littlecms2") and features.check("webp") and features.check("jpg"))
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    require(callable(api.DepthAnything3.inference) and callable(depth._load_da3) and callable(depth._resize_2d))
    checkpoint(lambda: None)


_verified_identity = None


def _identity(path, stat):
    return (path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def checkpoint(check):
    global _verified_identity
    from shared.utils.files_locator import locate_file
    path = Path(locate_file("depth/depth_anything_v3_metric_large_bf16.safetensors")).resolve(strict=True)
    stat = path.stat()
    require(path.is_file() and stat.st_size == PROFILE["checkpoint_bytes"], "Wrong depth checkpoint")
    identity = _identity(path, stat)
    if identity == _verified_identity:
        return path
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        require(identity == _identity(path, os.fstat(stream.fileno())))
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            check()
            digest.update(chunk)
    require(digest.hexdigest() == PROFILE["checkpoint_sha256"], "Depth checkpoint hash mismatch")
    require(identity == _identity(path, path.stat()), "Depth checkpoint changed")
    _verified_identity = identity
    return path


def plane(prediction, size, resize):
    import numpy as np
    w, h = size
    nw, nh = grid(w, h, LIMITS)

    def validate(values, width, height):
        require(values.shape == (1, height, width) and values.dtype == np.float32 and
                np.isfinite(values).all() and values.min() > 0, "Invalid depth prediction")

    validate(prediction, nw, nh)
    restored = resize(prediction, h, w, mode="bilinear", inverse=True)
    validate(restored, w, h)
    data = restored.astype("<f4", copy=False).tobytes(order="C")
    require(len(data) == w*h*4)
    return data, dict(native_width=nw, native_height=nh, depth_min=float(restored.min()),
                      depth_max=float(restored.max()))


def shared_reservation(state, stop):
    """Only WanGP's hybrid UI service owns the shared browser queue."""
    from shared.deepy.hybrid import HybridService, service_for
    from shared.utils import process_locks
    import torch

    service = service_for(state)
    require(isinstance(service, HybridService) and service_for(service._state) is service,
            "No shared WanGP service")
    return reservation_factory(state, service, process_locks, torch.cuda.synchronize, stop)


def reservation_factory(state, service, locks, synchronize, stop):
    gen = state.get("gen")

    def bound():
        return (isinstance(gen, dict) and state.get("gen") is gen and
                service._state.get("gen") is gen and state.service is service and
                service._state.service is service)

    require(bound(), "Ambiguous WanGP generation state")

    @contextmanager
    def reserve():
        owner = "midom_depth_" + uuid4().hex
        token = "process:" + owner
        acquired = False
        try:
            with locks.gen_lock:
                # Native try_acquire also accepts a retiring process:main.
                # release_gen can still clear that slot. Only take a vacant
                # slot, never evict a resident or pause an existing process.
                require(bound() and not service.generation_running and gen.get("queue") == []
                        and gen.get("inline_queue") is None and not gen.get("in_progress")
                        and not gen.get("main_process_running") and not gen.get("gpu_residents")
                        and gen.get("process_status") is None, "WanGP GPU busy or unavailable")
                gen.setdefault("process_names", {})[owner] = "Midom depth estimation"
                acquired = True
                locks.set_generation_state(gen, process_status=token)
            synchronize()
            yield
        finally:
            if acquired:
                try:
                    # Do not publish an idle GPU if pending CUDA work cannot
                    # be fenced. A failed fence requires operator intervention.
                    synchronize()
                    with locks.gen_lock:
                        require(bound() and gen.get("process_status") == token,
                                "Lost shared WanGP GPU ownership")
                        gen["process_names"].pop(owner, None)
                        locks.set_generation_state(gen, process_status=None)
                except BaseException:
                    stop()
                    raise

    return reserve


def estimate(image, job, worker, reserve, check):
    import torch
    from preprocessing.depth_anything_v3 import depth
    check()
    # The provider must coordinate with ALL GUI and API owners, not a private lock.
    with reserve():
        check()
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Depth needs CUDA BF16")
        path = checkpoint(check)
        check()
        model = None
        try:
            model = depth._load_da3(str(path), torch.device("cuda"), model_name=PROFILE["native_model"])
            check()
            start = time.monotonic()
            with torch.inference_mode():
                prediction = model.inference([image], process_res=PROFILE["process_res"],
                                             process_res_method="upper_bound_resize", export_format="npz")
            check()
            data, stats = plane(prediction.depth, image.size, depth._resize_2d)
            elapsed = round((time.monotonic() - start) * 1000)
        finally:
            del model
            try:
                torch.cuda.synchronize()
            finally:
                torch.cuda.empty_cache()
    check()
    metadata = {**job["processing"], **PROFILE, **PLANE, **stats, "processing_task": TASK,
                "processor_id": PROCESSOR, "worker_id": worker, "warnings": [], "inference_ms": elapsed}
    return data, metadata
