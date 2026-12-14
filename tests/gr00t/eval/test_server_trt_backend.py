import sys
from types import SimpleNamespace

from gr00t.deployment import online_trt
from gr00t.eval import run_gr00t_server as server
import pytest


@pytest.fixture
def backend_environment(monkeypatch, tmp_path):
    events = []
    policy = SimpleNamespace()

    def prepare(*args, **kwargs):
        events.append("prepare")
        return tmp_path / "engines"

    def load(**kwargs):
        events.append("policy")
        return policy

    class PolicyServer:
        def __init__(self, **kwargs):
            events.append("server")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            events.append("server-close")

        def run(self):
            events.append("run")

    runtime = SimpleNamespace(
        setup_tensorrt_engines=lambda *args: events.append("setup"),
        close_tensorrt_engines=lambda *args: events.append("trt-close"),
    )
    monkeypatch.setitem(sys.modules, "scripts.deployment.trt.trt_model_forward", runtime)
    monkeypatch.setattr(online_trt, "prepare_trt_engines", prepare)
    monkeypatch.setattr(server, "Gr00tPolicy", load)
    monkeypatch.setattr(server, "ReplayPolicy", load)
    monkeypatch.setattr(server, "PolicyServer", PolicyServer)
    return events, runtime


def test_online_defaults_to_trt_before_binding_server(backend_environment, tmp_path):
    events, _ = backend_environment
    config = server.ServerConfig(model_path=str(tmp_path))
    assert config.inference_mode == "tensorrt"
    assert config.trt_execution_profile == "auto"
    server.main(config)
    assert events == ["prepare", "policy", "setup", "server", "run", "server-close", "trt-close"]


@pytest.mark.parametrize("profile", ["auto", "baseline", "optimized"])
@pytest.mark.parametrize("vit_precision", ["bf16", "fp32"])
def test_server_passes_execution_profile_to_online_builder(
    backend_environment, monkeypatch, tmp_path, profile, vit_precision
):
    calls = []

    def prepare(*args, **kwargs):
        calls.append(kwargs)
        return tmp_path / "engines"

    monkeypatch.setattr(online_trt, "prepare_trt_engines", prepare)
    server.main(
        server.ServerConfig(
            model_path=str(tmp_path),
            trt_execution_profile=profile,
            trt_vit_precision=vit_precision,
        )
    )
    assert calls[0]["execution_profile"] == profile
    assert calls[0]["vit_precision"] == vit_precision


def test_explicit_pytorch_skips_build_load_and_cleanup(backend_environment, tmp_path):
    events, _ = backend_environment
    server.main(
        server.ServerConfig(model_path=str(tmp_path), inference_mode="pytorch", device="cpu")
    )
    assert events == ["policy", "server", "run", "server-close"]


def test_first_observation_flag_does_not_change_pytorch_startup(backend_environment, tmp_path):
    events, _ = backend_environment
    server.main(
        server.ServerConfig(
            model_path=str(tmp_path),
            inference_mode="pytorch",
            device="cpu",
            trt_build_on_first_observation=True,
        )
    )
    assert events == ["policy", "server", "run", "server-close"]


def test_server_passes_recap_default_to_loaded_policy(backend_environment, monkeypatch, tmp_path):
    policy = SimpleNamespace()
    monkeypatch.setattr(server, "Gr00tPolicy", lambda **kwargs: policy)
    server.main(
        server.ServerConfig(
            model_path=str(tmp_path), inference_mode="pytorch", recap_condition="unconditional"
        )
    )
    assert policy.recap_condition == "unconditional"


def test_replay_policy_does_not_build_trt(backend_environment):
    events, _ = backend_environment
    server.main(
        server.ServerConfig(
            dataset_path="replay", execution_horizon=1, embodiment_tag="LIBERO_PANDA"
        )
    )
    assert events == ["policy", "server", "run", "server-close"]


def test_build_failure_never_loads_policy_or_binds_server(
    backend_environment, monkeypatch, tmp_path
):
    events, _ = backend_environment

    def fail(*args, **kwargs):
        raise RuntimeError("build failed")

    monkeypatch.setattr(online_trt, "prepare_trt_engines", fail)
    with pytest.raises(RuntimeError, match="build failed"):
        server.main(server.ServerConfig(model_path=str(tmp_path)))
    assert events == []


def test_load_failure_closes_partial_engines_without_binding(backend_environment, tmp_path):
    events, runtime = backend_environment

    def fail(*args):
        events.append("setup")
        raise RuntimeError("engine failed")

    runtime.setup_tensorrt_engines = fail
    with pytest.raises(RuntimeError, match="engine failed"):
        server.main(server.ServerConfig(model_path=str(tmp_path)))
    assert events == ["prepare", "policy", "setup", "trt-close"]


def test_first_observation_mode_does_not_load_policy_at_startup(
    backend_environment, monkeypatch, tmp_path
):
    events, _ = backend_environment
    import gr00t.deployment.lazy_trt as lazy_trt

    monkeypatch.setattr(
        lazy_trt,
        "load_checkpoint_contract",
        lambda model_path, embodiment: ({"video": object()}, {"use_training_time_rtc": False}),
    )

    def fail_policy(**kwargs):
        raise AssertionError("GPU policy must wait for the first real observation")

    monkeypatch.setattr(server, "Gr00tPolicy", fail_policy)
    server.main(
        server.ServerConfig(
            model_path=str(tmp_path),
            trt_build_on_first_observation=True,
        )
    )
    assert events == ["server", "run", "server-close"]
