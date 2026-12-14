import ast
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


SOURCE = Path(__file__).resolve().parents[3] / "scripts/deployment/trt/trt_model_forward.py"


@pytest.mark.parametrize("requested", [None, "0", "1"])
@pytest.mark.parametrize("cache_enabled", [False, True])
def test_llm_graph_capture_is_opt_in_without_disabling_vit_or_inference_cache(
    monkeypatch, requested, cache_enabled
):
    tree = ast.parse(SOURCE.read_text())
    definition = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_backbone_cuda_graph_enabled"
    )
    namespace = {"os": os}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(SOURCE), "exec"), namespace)
    if requested is None:
        monkeypatch.delenv("GROOT_TRT_LLM_CUDA_GRAPH", raising=False)
    else:
        monkeypatch.setenv("GROOT_TRT_LLM_CUDA_GRAPH", requested)
    enabled = namespace["_backbone_cuda_graph_enabled"]
    policy = SimpleNamespace(inference_cache=cache_enabled)
    assert enabled(policy, "vit") is cache_enabled
    assert enabled(policy, "llm") is (cache_enabled and requested == "1")


@pytest.fixture
def graph_engine_class():
    pytest.importorskip("tensorrt")
    from scripts.deployment.trt.trt_torch import Engine

    tree = ast.parse(SOURCE.read_text())
    definitions = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name in {"GraphSafeEngine", "BackboneGraphEngine"}
    ]
    namespace = {"Engine": Engine, "torch": torch, "logger": logging.getLogger(__name__)}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["BackboneGraphEngine"]


@pytest.fixture
def engine_path(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    trt = pytest.importorskip("tensorrt")
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    pixels = network.add_input("pixels", trt.float32, (-1, 8))
    context = network.add_input("context", trt.float32, (-1, 8))
    output = network.add_elementwise(pixels, context, trt.ElementWiseOperation.SUM).get_output(0)
    output.name = "embeddings"
    network.mark_output(output)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 * 1024 * 1024)
    profile = builder.create_optimization_profile()
    for name in ("pixels", "context"):
        profile.set_shape(name, (1, 8), (2, 8), (4, 8))
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    assert serialized is not None
    path = tmp_path / "backbone.engine"
    path.write_bytes(bytes(serialized))
    return str(path)


@pytest.mark.gpu
@pytest.mark.parametrize("enabled", [False, True])
def test_real_trt_replays_use_new_inputs_and_retire_graph_on_shape_change(
    graph_engine_class, engine_path, enabled
):
    engine = graph_engine_class(engine_path, enable_cuda_graph=enabled)
    try:
        pointer = None
        for iteration in range(4):
            pixels = torch.full((2, 8), float(iteration), device="cuda")
            context = torch.arange(16, device="cuda", dtype=torch.float32).reshape(2, 8) + iteration
            for name in ("pixels", "context"):
                engine.set_runtime_tensor_shape(name, pixels.shape)
            result = engine(pixels, context=context)["embeddings"]
            torch.testing.assert_close(result, pixels + context, rtol=0, atol=0)
            assert engine.last_execution_mode == ("cuda_graph" if enabled else "async_eager")
            if enabled:
                if pointer is not None:
                    assert result.data_ptr() == pointer
                pointer = result.data_ptr()
        with pytest.raises(ValueError, match="Expected backbone engine inputs"):
            engine(pixels)
        pixels = torch.ones(3, 8, device="cuda")
        for name in ("pixels", "context"):
            engine.set_runtime_tensor_shape(name, pixels.shape)
        result = engine(pixels, pixels, return_list=True, synchronize=True)[0]
        torch.testing.assert_close(result, pixels * 2, rtol=0, atol=0)
        assert engine._graph is None
        assert engine.last_execution_mode == "async_eager"
    finally:
        engine.close()
        engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine(pixels, pixels)


@pytest.mark.gpu
def test_real_trt_capture_failure_falls_back_without_stale_inputs(
    graph_engine_class, engine_path, monkeypatch, caplog
):
    engine = graph_engine_class(engine_path)
    calls = []

    def fail():
        calls.append(True)
        raise RuntimeError("capture unavailable")

    monkeypatch.setattr(engine, "_capture_graph", fail)
    try:
        for value in (1.0, 2.0):
            pixels = torch.full((2, 8), value, device="cuda")
            for name in ("pixels", "context"):
                engine.set_runtime_tensor_shape(name, pixels.shape)
            result = engine(pixels, pixels)["embeddings"]
            torch.testing.assert_close(result, pixels * 2, rtol=0, atol=0)
            assert engine.last_execution_mode == "async_eager"
        assert calls == [True]
        warnings = [record for record in caplog.records if "graph disabled" in record.message]
        assert len(warnings) == 1
        assert warnings[0].exc_info is None
    finally:
        engine.close()


@pytest.mark.gpu
def test_real_capture_invalidation_restores_context_and_keeps_async_inference_working(
    graph_engine_class, engine_path, monkeypatch, caplog
):
    engine = graph_engine_class(engine_path)
    initial_context = engine.execution_context
    base_class = graph_engine_class.__bases__[0]
    original_forward = base_class.forward
    warmup_streams, capture_streams = [], []
    random_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(random_graph):
        random_output = torch.rand(8, device="cuda")
    rng_state = torch.cuda.get_rng_state()

    def invalidate(self, *args, **kwargs):
        result = original_forward(self, *args, **kwargs)
        stream = torch.cuda.current_stream().cuda_stream
        if torch.cuda.is_current_stream_capturing():
            capture_streams.append(stream)
            torch.cuda.synchronize()
        else:
            warmup_streams.append(stream)
        return result

    monkeypatch.setattr(base_class, "forward", invalidate)
    try:
        for value in (1.0, 2.0, 3.0):
            pixels = torch.full((2, 8), value, device="cuda")
            for name in ("pixels", "context"):
                engine.set_runtime_tensor_shape(name, pixels.shape)
            result = engine(pixels, pixels)["embeddings"]
            torch.testing.assert_close(result, pixels * 2, rtol=0, atol=0)
            assert engine.last_execution_mode == "async_eager"
            assert engine.execution_context is not initial_context
            assert engine._graph is None
            assert not engine._graph_inputs
            assert torch.equal(torch.cuda.get_rng_state(), rng_state)
        assert len(capture_streams) == 1
        assert warmup_streams[:2] == capture_streams * 2
        warnings = [record for record in caplog.records if "graph disabled" in record.message]
        assert len(warnings) == 1
        assert warnings[0].exc_info is None
        random_graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(random_output).all()
        assert torch.isfinite(torch.rand(8, device="cuda")).all()
    finally:
        engine.close()


@pytest.mark.gpu
def test_async_execution_failure_after_capture_failure_is_not_swallowed(
    graph_engine_class, engine_path, monkeypatch
):
    engine = graph_engine_class(engine_path)
    base_class = graph_engine_class.__bases__[0]

    def fail_capture():
        raise RuntimeError("capture unavailable")

    def fail_execution(self, *args, **kwargs):
        raise RuntimeError("ordinary TRT execution also failed")

    monkeypatch.setattr(engine, "_capture_graph", fail_capture)
    monkeypatch.setattr(base_class, "forward", fail_execution)
    try:
        pixels = torch.ones(2, 8, device="cuda")
        for name in ("pixels", "context"):
            engine.set_runtime_tensor_shape(name, pixels.shape)
        with pytest.raises(RuntimeError, match="ordinary TRT execution also failed"):
            engine(pixels, pixels)
        assert engine._capture_failed
    finally:
        engine.close()
