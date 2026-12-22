"""Production depth adapter, offline only. No model weights or network."""
import base64
import hashlib
import json
import sys
import threading
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from test_depth_contract_draft import candidate, cap, claim, draft, meta, mutated
from test_overlay_png_on_video import load_plugin_module, plugin_instance

bridge = load_plugin_module()
depth = bridge._depth_module()
target = claim["target"]
synthetic = draft["synthetic"]
source = base64.b64decode(synthetic["source_png_base64"])
plane = bytes.fromhex(draft["mapping_only"][synthetic["plane_vector_index"]]["hex"]) * synthetic["repeat"]


def test_wire():
    assert depth.capability() == cap
    depth.validate_claim(claim, candidate, 80, target, cap)
    assert depth.upload_form(plane) == draft["upload"]["form"]
    for key in ("receipt", "receipt_replay"):
        result = depth.completion(claim, draft[key], hashlib.sha256(plane).hexdigest(), meta)
        assert result == draft["completion"]
        for ack in ("completion_ack", "completion_replay_ack"):
            depth.check_ack(result, draft[ack])
            bad = deepcopy(draft[ack])
            bad["result"]["artifacts"][0]["artifact_index"] = False
            with pytest.raises(ValueError):
                depth.check_ack(result, bad)


@pytest.mark.parametrize("case", draft["receipt_rejections"])
def test_bad_receipt(case):
    with pytest.raises((KeyError, ValueError)):
        depth.completion(claim, mutated("receipt", case), hashlib.sha256(plane).hexdigest(), meta)


@pytest.mark.parametrize("raw", ['{"ok":true,"ok":false}', '{"result":NaN}', '{"n":1e999}'])
def test_invalid_json(raw):
    with pytest.raises(ValueError):
        depth.parse(raw)


@pytest.mark.parametrize("lower", draft["lower_worker_caps"])
def test_limits(lower):
    small = deepcopy(cap)
    small["limits"][depth.TASK].update(lower)
    with pytest.raises(ValueError):
        depth.validate_candidate(candidate, 80, target, small)
    job = deepcopy(claim)
    job["limits"].update(lower)
    with pytest.raises(ValueError):
        depth.validate_claim(job, candidate, 80, target, cap)


@pytest.mark.parametrize("case", draft["geometry_cases"])
def test_grid(case):
    try:
        grid = list(depth.grid(case["width"], case["height"], depth.LIMITS))
    except ValueError:
        grid = None
    assert grid == case["expected_grid"]


@pytest.mark.parametrize("case", draft["color_cases"], ids=lambda c: c["case"])
def test_pixels(case):
    from PIL import ImageCms
    data = base64.b64decode(case["png_base64"])
    job = deepcopy(claim)
    job["processing"].update(encoded_width=256, width=256, encoded_height=256, height=256,
                             exif_orientation=case["exif_orientation"], input_sha256=case["sha256"])
    job["inputs"][0]["bytes"] = len(data)
    if "reject" in case:
        with pytest.raises((ValueError, OSError, ImageCms.PyCMSError)):
            depth.decode(data, job)
    else:
        assert hashlib.sha256(depth.decode(data, job).tobytes()).hexdigest() == case["upright_rgb_sha256"]


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf])
def test_invalid_prediction(value):
    a = np.ones((1, 672, 1008), np.float32)
    a[0, 0, 0] = value
    with pytest.raises(ValueError):
        depth.plane(a, (384, 256), None)
    with pytest.raises(ValueError):
        depth.plane(np.ones_like(a), (384, 256), lambda *args, **kw: a[:, :256, :384])


@pytest.fixture
def worker():
    plugin = plugin_instance(bridge)
    connection = bridge.ConnectionContext("test", "http://midom.test", 80, "secret", 10, 20, 30, "Fixture", 1, "")
    plugin._stop_event = threading.Event()
    plugin._reset_idle_backoff_for_active_use = lambda *args, **kw: None
    return plugin, connection


def test_disabled(worker):
    plugin, conn = worker
    assert plugin._depth_capability() is None
    assert not plugin._candidate_is_compatible(candidate, conn)
    with pytest.raises(ValueError):
        plugin._validate_job(claim, conn)


def test_paired_depth_discovery_and_preflight(worker, monkeypatch):
    plugin, conn = worker
    dev = replace(conn, api_base_url="http://localhost:50002", allow_insecure_local_dev=True)
    live = replace(conn, api_base_url="https://midombot.com")
    plugin._depth_reservation_provider = lambda: nullcontext
    monkeypatch.setattr(depth, "preflight", lambda: None)
    base = {"media_processing": [], "models": []}
    assert plugin._with_depth_capability(base)["media_processing"] == [cap]
    assert base["media_processing"] == []
    assert plugin._candidate_is_compatible(candidate, dev)
    assert plugin._candidate_is_compatible(candidate, live)
    assert not plugin._candidate_is_compatible(candidate, replace(live, project_id=999))
    assert not plugin._candidate_is_compatible(candidate, replace(live, worker_id=999))
    assert not depth.report_fits(dict(base, models=[{}] * 257))
    assert not depth.report_fits(dict(base, media_processing=[{}] * 65))
    assert not depth.report_fits(dict(base, models=["x" * 4096] * 65))
    assert not depth.report_fits(dict(base, models=["x" * 4097]))
    plugin._depth_reservation_provider = lambda: None
    assert not plugin._candidate_is_compatible(candidate, dev)
    plugin._depth_reservation_provider = lambda: nullcontext

    def missing():
        raise FileNotFoundError("missing checkpoint")

    monkeypatch.setattr(depth, "preflight", missing)
    assert plugin._with_depth_capability(base) is base
    assert not plugin._candidate_is_compatible(candidate, dev)
    with pytest.raises(ValueError, match="not qualified"):
        plugin._run_depth_job(live, claim, candidate)


class Response:
    status_code = 200

    def __init__(self, obj):
        self.content = obj if isinstance(obj, bytes) else json.dumps(obj).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def iter_content(self, size):
        yield self.content

    def raise_for_status(self):
        pass

    def json(self):
        return json.loads(self.content)


@pytest.mark.parametrize("case", ["success", "upload_timeout", "complete_timeout", "bad_receipt",
                                   "cancel", "heartbeat_cancel", "oom", "expired", "wrong_source", "changed_recipe", "redirect"])
def test_poll_to_ack(monkeypatch, worker, case):
    plugin, conn = worker
    job = deepcopy(claim)
    job["lease_expires_at"] = "2000-01-01T00:00:00Z" if case == "expired" else "2099-01-01T00:00:00Z"
    if case == "changed_recipe":
        job["processing"]["recipe_version"] = "other"
    calls, updates, requests, logs = [], [], [], []
    plugin._log = lambda msg, **kw: logs.append(msg)
    plugin._post_job_update = lambda c, j, status, data: updates.append((status, data))
    plugin._depth_capability = lambda *args: depth.capability()
    plugin._depth_reservation_provider = lambda: nullcontext
    beat = threading.Event()
    if case == "heartbeat_cancel":
        def heartbeat(conn):
            plugin._cancel_requested_by_midom = True
            beat.set()

        monkeypatch.setattr(bridge, "JOB_KEEPALIVE_SECONDS", 0.01)
        plugin._heartbeat_once = heartbeat

    def get(url, **kw):
        if url.endswith("/candidates"):
            return Response({"jobs": [candidate]})
        requests.append((url, kw))
        reply = Response(source[::-1] if case == "wrong_source" else source)
        if case == "redirect":
            reply.status_code = 302
        return reply

    def post(url, **kw):
        route = url.split("/")[-1]
        calls.append(route)
        requests.append((url, kw))
        if route == "claim":
            return Response(job)
        if route == "artifacts":
            if case == "upload_timeout":
                raise TimeoutError
            return Response({} if case == "bad_receipt" else draft["receipt"])
        if case == "complete_timeout":
            raise TimeoutError
        return Response(draft["completion_ack"])

    def estimate(image, *args):
        calls.append("inference")
        if case == "heartbeat_cancel":
            assert beat.wait(2)
        if case == "cancel":
            plugin._active_job.cancel()
        if case == "oom":
            raise MemoryError
        return plane, meta

    monkeypatch.setattr(depth, "estimate", estimate)
    monkeypatch.setattr(bridge.requests, "get", get)
    monkeypatch.setattr(bridge.requests, "post", post)
    assert plugin._poll_connection_once(conn)
    assert plugin._active_job is None and plugin._active_job_id is None
    assert all(kw["allow_redirects"] is False for _, kw in requests)
    assert requests[0][1]["json"] == draft["claim_request"]
    failures = [v for k, v in updates if k == "fail"]
    if case in ("expired", "wrong_source", "changed_recipe", "redirect"):
        assert calls == ["claim"]
        assert bool(failures) == (case != "expired")
    elif case in ("cancel", "heartbeat_cancel", "oom"):
        assert calls == ["claim", "inference"] and len(failures) == 1
        assert (failures[0]["reason"] == "cancel_requested") == (case != "oom")
    else:
        assert not failures
        assert requests[1][0] == conn.api_base_url + claim["inputs"][0]["download_url"]
        assert requests[2][1]["data"] == draft["upload"]["form"]
        assert requests[2][1]["files"]["file"][1] == plane
        expected = ["claim", "inference", "artifacts"]
        if case in ("success", "complete_timeout"):
            expected.append("complete")
            assert requests[3][1]["json"] == draft["completion"]
        assert calls == expected
        assert any("unconfirmed" in s for s in logs) == (case != "success")


@pytest.mark.parametrize("case", ["success", "oom", "cancel", "busy", "sync"])
def test_native_lifetime(monkeypatch, case):
    torch = pytest.importorskip("torch")
    events = []

    @contextmanager
    def reserve():
        if case == "busy":
            raise RuntimeError("busy")
        events.append("acquire")
        try:
            yield
        finally:
            events.append("release")

    def check():
        if case == "cancel" and "forward" in events:
            raise RuntimeError("cancel")

    def load(path, device, model_name):
        assert model_name == "da3metric-large" and device.type == "cuda"
        events.append("load")
        return SimpleNamespace(inference=infer)

    def infer(images, **kw):
        assert len(images) == 1 and images[0].size == (384, 256)
        assert kw == dict(process_res=1008, process_res_method="upper_bound_resize", export_format="npz")
        events.append("forward")
        if case == "oom":
            raise RuntimeError("oom")
        return SimpleNamespace(depth=np.ones((1, 672, 1008), np.float32))

    def resize(a, h, w, **kw):
        assert kw == dict(mode="bilinear", inverse=True)
        return np.frombuffer(plane, "<f4").reshape(1, h, w)

    monkeypatch.setattr(depth, "checkpoint", lambda check: "mock")
    native = SimpleNamespace(_load_da3=load, _resize_2d=resize)
    monkeypatch.setitem(sys.modules, "preprocessing.depth_anything_v3", SimpleNamespace(depth=native))
    for name in ("is_available", "is_bf16_supported"):
        monkeypatch.setattr(torch.cuda, name, lambda: True)
    def synchronize():
        events.append("sync")
        if case == "sync":
            raise RuntimeError("sync")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("cleanup"))
    image = depth.decode(source, claim)
    if case == "success":
        data, stats = depth.estimate(image, claim, 80, reserve, check)
        assert data == plane and dict(stats, inference_ms=125) == meta
    else:
        with pytest.raises(RuntimeError, match=case):
            depth.estimate(image, claim, 80, reserve, check)
    assert events == ([] if case == "busy" else ["acquire", "load", "forward", "sync", "cleanup", "release"])


def test_local_checkpoint_identity(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"first")
    locator = SimpleNamespace(locate_file=lambda name: path)
    monkeypatch.setitem(sys.modules, "shared.utils.files_locator", locator)
    monkeypatch.setattr(depth, "_verified_identity", None)
    monkeypatch.setitem(depth.PROFILE, "checkpoint_bytes", 5)
    monkeypatch.setitem(depth.PROFILE, "checkpoint_sha256", hashlib.sha256(b"first").hexdigest())
    checks = []
    for _ in range(2):
        assert depth.checkpoint(lambda: checks.append(True)) == path
    assert checks == [True]
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"other")
    replacement.replace(path)
    with pytest.raises(ValueError, match="hash"):
        depth.checkpoint(lambda: None)


def test_oversized_reply():
    with pytest.raises(ValueError, match="Oversized"):
        depth.reply(Response(b" " * 32769))
