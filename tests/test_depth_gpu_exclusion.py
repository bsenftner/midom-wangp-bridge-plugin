"""Offline integration with WanGP lock code. Never initialize CUDA or Gradio."""
import ast
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

from test_depth_processing import depth


ROOT = Path(__file__).resolve().parents[3] / "shared"


def load(path, name):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ui(monkeypatch):
    if not (ROOT / "deepy/hybrid.py").is_file():
        pytest.skip("Requires WanGP checkout")
    # Extract only the real SharedState declaration, not the service startup.
    source = ROOT / "deepy/hybrid.py"
    tree = ast.parse(source.read_text(encoding="utf8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SharedState")
    ns = {"deepcopy": deepcopy}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), ns)
    state = ns["SharedState"](gen={"queue": []})
    service = SimpleNamespace(_state=state, generation_running=False)
    state.service = service
    other = deepcopy(state)
    assert other["gen"] is state["gen"]
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "shared.utils.generation_state",
                        load(ROOT / "utils/generation_state.py", "test_native_gen"))
    locks = load(ROOT / "utils/process_locks.py", "test_native_locks")
    stopped = threading.Event()
    reserve = depth.reservation_factory(other, service, locks, lambda: None, stopped.set)
    return SimpleNamespace(state=state, other=other, service=service, gen=state["gen"],
                           reserve=reserve, locks=locks, stopped=stopped)


def test_gui_first_and_retirement_gap(ui):
    ui.locks.set_main_generation_running(ui.state, True)
    assert ui.locks.acquire_main_GPU_ressources(ui.state)
    for running in (True, False):
        ui.locks.set_main_generation_running(ui.state, running)
        with pytest.raises(ValueError, match="busy"):
            with ui.reserve():
                pytest.fail("Entered a main-owned slot")
        assert ui.gen["process_status"] == "process:main"
    assert not ui.stopped.is_set()


def test_depth_first_other_tab_waits_then_acquires(ui):
    waiting = threading.Event()
    acquired = threading.Event()

    def main():
        if ui.locks.acquire_main_GPU_ressources(ui.state):
            acquired.set()

    ui.gen["state_change_callback"] = lambda: waiting.set() if "waiting" in ui.gen.get("status", "") else None
    worker = threading.Thread(target=main, daemon=True)
    with ui.reserve():
        owner = ui.gen["process_status"]
        worker.start()
        assert waiting.wait(2)
        assert not acquired.is_set() and ui.gen["process_status"] == owner
        assert not ui.locks.try_acquire_GPU_ressources(ui.other, "other", "Other")
    worker.join(2)
    assert acquired.is_set() and not worker.is_alive()
    assert ui.gen["process_status"] == "process:main" and not ui.gen["process_names"]


@pytest.mark.parametrize("busy", [{"queue": [1]}, {"inline_queue": {}}, {"in_progress": True},
                                  {"gpu_residents": {"x": {}}}, {"process_status": "request:pause"}])
def test_busy_unchanged(ui, busy):
    ui.gen.update(busy)
    before = ui.gen.copy()
    with pytest.raises(ValueError):
        with ui.reserve():
            pytest.fail("Busy GPU admitted")
    assert ui.gen == before and not ui.stopped.is_set()


def test_detached_tab(ui):
    ui.other["gen"] = deepcopy(ui.gen)
    with pytest.raises(ValueError):
        with ui.reserve():
            pytest.fail("Detached tab admitted")


def test_cancellation_releases_after_cleanup(ui):
    with pytest.raises(RuntimeError, match="cancel"):
        with ui.reserve():
            raise RuntimeError("cancel")
    assert ui.gen["process_status"] is None and not ui.stopped.is_set()
    assert ui.locks.acquire_main_GPU_ressources(ui.state)


def test_owner_change(ui):
    with pytest.raises(ValueError, match="ownership"):
        with ui.reserve():
            ui.gen["process_status"] = "process:other"
    assert ui.stopped.is_set() and ui.gen["process_status"] == "process:other"


@pytest.mark.parametrize("fail_at", [1, 2])
def test_fence_error(ui, fail_at):
    calls = []

    def fence():
        calls.append(1)
        if len(calls) == fail_at:
            raise RuntimeError("fence")

    reserve = depth.reservation_factory(ui.other, ui.service, ui.locks, fence, ui.stopped.set)
    with pytest.raises(RuntimeError, match="fence"):
        with reserve():
            assert fail_at == 2
    assert len(calls) == 2
    assert ui.stopped.is_set() == (fail_at == 2)
    assert (ui.gen["process_status"] is None) == (fail_at == 1)
