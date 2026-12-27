"""Repeating problems message once on and once off; the panel's "Use another model" card."""

import sys
import threading
import time

import pytest
from test_service import FakeGames, FakeGpu, FakeUsers, FakeWorkload

from aigovernor import notify, panel, service, state, winapi, workloads

# ---- notify.Alerts ------------------------------------------------------------------------------------------------


def test_alert_sends_once_while_active_and_once_on_clear():
    sent = []
    a = notify.Alerts(sent.append)
    assert a.raise_("k", "broken")
    assert not a.raise_("k", "broken again")
    assert not a.raise_("k", "and again")
    assert a.clear("k", "fixed")
    assert not a.clear("k", "fixed twice")
    assert sent == ["broken", "fixed"]


def test_clearing_an_alert_that_never_fired_says_nothing():
    sent = []
    a = notify.Alerts(sent.append)
    assert not a.clear("k", "fixed")
    assert sent == []


# ---- the primary's start alert ------------------------------------------------------------------------------------


class RefusingPrimary(FakeWorkload):
    """A primary whose start is refused until `allow` is set, like a start script that sees another model loaded."""

    def __init__(self):
        super().__init__("My model", role="primary", pids={500})
        self.on, self.allow = False, False

    def start(self, cfg, on_fail=None):
        self.starts += 1
        if self.allow:
            self.on = True
            return True
        if on_fail:
            on_fail("the start command said: REFUSED: another model is loaded")
        return False


@pytest.fixture
def svc_rig(cfg, monkeypatch):
    sent = []
    monkeypatch.setattr(notify, "send", lambda c, text: sent.append(text))
    monkeypatch.setattr(winapi, "gpu_memory", lambda: ({}, 0.0))
    small = FakeWorkload(
        "LM Studio", stop_on=("priority_user",), pids={600}
    )  # holds < other_gpu_gb
    primary = RefusingPrimary()
    svc = service.Service(
        cfg,
        games=FakeGames(),
        gpu=FakeGpu(),
        users=FakeUsers(),
        primary=primary,
        secondaries=[small],
    )
    return svc, primary, small, sent


def test_a_refused_start_messages_once_then_once_when_it_starts(svc_rig):
    svc, primary, _small, sent = svc_rig
    t = time.time()
    for i in range(10):  # ten refusals in a row (every start_backoff_seconds in real life)
        svc.step(now=t + i)
    alerts = [m for m in sent if "can't start" in m]
    assert primary.starts == 10 and len(alerts) == 1
    assert "REFUSED: another model is loaded" in alerts[0]
    assert (
        "LM Studio" in alerts[0] and "Empty GPU now" in alerts[0]
    )  # what blocks it, how to clear it
    primary.allow = True
    for i in range(10, 15):
        svc.step(now=t + i)
    cleared = [m for m in sent if "start problem has cleared" in m]
    assert len(cleared) == 1
    assert len([m for m in sent if "can't start" in m]) == 1


def test_a_new_refusal_after_it_cleared_messages_again(svc_rig):
    svc, primary, _small, sent = svc_rig
    t = time.time()
    svc.step(now=t)
    primary.allow = True
    svc.step(now=t + 1)
    primary.on, primary.allow = False, False  # it crashed and the start is refused again
    svc.step(now=t + 2)
    svc.step(now=t + 3)
    assert len([m for m in sent if "can't start" in m]) == 2
    assert len([m for m in sent if "has cleared" in m]) == 1


def test_process_workload_reports_the_start_commands_last_line(cfg, isolated_home):
    w = workloads.ProcessWorkload(
        {
            "name": "Stand-in",
            "role": "primary",
            "match": {"exe": "never-matches.exe"},
            "start": [
                sys.executable,
                "-c",
                "print('starting'); print('REFUSED: test reason'); raise SystemExit(2)",
            ],
            "start_timeout_seconds": 20,
        }
    )
    got, done = [], threading.Event()
    assert w.start(cfg, on_fail=lambda why: (got.append(why), done.set()))
    assert done.wait(20)
    assert got == ["the start command said: REFUSED: test reason"]


def test_process_workload_reports_a_refused_start_check(cfg):
    w = workloads.ProcessWorkload(
        {
            "name": "Big",
            "role": "primary",
            "match": {"exe": "x.exe"},
            "start": ["x.exe"],
            "vram_gb": 12,
        }
    )
    got = []
    w.start_check = lambda c: (False, "3.0 GB GPU memory free, Big needs ~12 GB")
    assert not w.start(cfg, on_fail=got.append)
    assert got == ["3.0 GB GPU memory free, Big needs ~12 GB"]


# ---- repeated stops while a priority user is present --------------------------------------------------------------


class StaysOn(FakeWorkload):
    """Like ComfyUI: `stop` clears its queue, but the server keeps running, so every pass "stops" it again."""

    def stop(self):
        self.stops += 1
        return [f"{self.name} (queue cleared)"]


def test_a_workload_stopped_on_every_pass_is_reported_once(cfg, monkeypatch):
    sent = []
    monkeypatch.setattr(notify, "send", lambda c, text: sent.append(text))
    monkeypatch.setattr(winapi, "gpu_memory", lambda: ({}, 0.0))
    comfy = StaysOn("ComfyUI", stop_on=("priority_user",), pids={700})
    users = FakeUsers()
    primary = FakeWorkload("My model", role="primary", pids={500})
    svc = service.Service(
        cfg, games=FakeGames(), gpu=FakeGpu(), users=users, primary=primary, secondaries=[comfy]
    )
    t = time.time()
    svc.step(now=t)
    users.here = ["Alex"]
    for i in range(1, 8):  # seven enforcement passes, priority_enforce_seconds apart
        svc.step(now=t + i * (cfg["priority_enforce_seconds"] + 1))
    assert comfy.stops == 7
    mentions = [m for m in sent if "ComfyUI" in m]
    assert len(mentions) == 1  # the login message names it; the repeats say nothing


# ---- Use another model --------------------------------------------------------------------------------------------


class FakeLms(FakeWorkload):
    type = "lmstudio"

    def __init__(self):
        super().__init__("LM Studio", stop_on=("priority_user",), pids={600})
        self.on, self.loaded_models, self.load_calls = True, ["old-model"], []

    def _app_running(self):
        return True

    def loaded(self):
        return list(self.loaded_models)

    def models(self):
        return [{"key": "qwen3-14b", "name": "Qwen3 14B", "gb": 9.0}]

    def stop(self):
        done = [f"LM Studio model {m}" for m in self.loaded_models]
        self.loaded_models = []
        return done

    def load(self, key):
        self.load_calls.append(key)
        self.loaded_models = [key]
        return True, "Model loaded."


@pytest.fixture
def lms_panel(cfg):
    lms = FakeLms()
    primary = FakeWorkload("My model", role="primary", pids={500})
    svc = service.Service(
        cfg, games=FakeGames(), gpu=FakeGpu(), users=FakeUsers(), primary=primary, secondaries=[lms]
    )
    return panel.Panel(cfg, svc), svc, primary, lms


def wait_job(p, timeout=10):
    t0 = time.time()
    while p.job["running"] and time.time() - t0 < timeout:
        time.sleep(0.05)
    assert not p.job["running"]


def test_use_another_model_pauses_unloads_and_loads(lms_panel):
    p, _svc, primary, lms = lms_panel
    primary.on = False  # the service stops it once the pause is seen; here it is already off
    assert p.use_model("qwen3-14b") == {"ok": True}
    wait_job(p)
    assert state.read_override()["mode"] == "pause"
    assert lms.load_calls == ["qwen3-14b"]
    steps = " | ".join(p.job["steps"])
    assert "unloaded LM Studio model old-model" in steps and "loaded qwen3-14b" in steps
    assert p.job["kind"] == "use"


def test_use_another_model_keeps_gpu_to_me(lms_panel):
    p, _svc, primary, _lms = lms_panel
    primary.on = False
    state.set_override("gpu_mine")
    p.use_model("qwen3-14b")
    wait_job(p)
    assert state.read_override()["mode"] == "gpu_mine"


def test_use_another_model_refuses_an_unknown_model(lms_panel):
    p, *_ = lms_panel
    with pytest.raises(ValueError):
        p.use_model("not-downloaded")


def test_done_unloads_and_gives_the_gpu_back_at_once(lms_panel):
    p, _svc, _primary, lms = lms_panel
    lms.loaded_models = ["qwen3-14b"]
    out = p.done_model()
    assert out["unloaded"] == ["LM Studio model qwen3-14b"] and out["mode"] == "auto"
    ov = state.read_override()
    assert ov["mode"] == "auto" and ov.get("resume_now") is True


def test_status_has_no_lmstudio_card_without_an_lmstudio_workload(cfg):
    svc = service.Service(
        cfg,
        games=FakeGames(),
        gpu=FakeGpu(),
        users=FakeUsers(),
        primary=FakeWorkload("My model", role="primary"),
        secondaries=[],
    )
    assert panel.Panel(cfg, svc)._lmstudio_status() is None


def test_status_lists_lmstudio_models(lms_panel):
    p, *_ = lms_panel
    lm = p._lmstudio_status()
    assert lm["running"] and lm["loaded"] == ["old-model"] and lm["models"][0]["key"] == "qwen3-14b"


def test_no_is_back_message_while_the_start_is_refused(svc_rig):
    svc, primary, _small, sent = svc_rig
    t = time.time()
    state.set_override("pause")
    svc.step(now=t)
    state.set_override("auto")
    for i in range(1, 6):
        svc.step(now=t + i)
    assert not any("is back" in m for m in sent)
    assert len([m for m in sent if "can't start" in m]) == 1
    primary.allow = True
    svc.step(now=t + 10)
    assert [m for m in sent if "has started" in m] and not any("is back" in m for m in sent)
