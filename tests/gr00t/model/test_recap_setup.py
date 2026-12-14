from contextlib import nullcontext
from unittest.mock import Mock

from gr00t.configs.base_config import get_default_config
from gr00t.model.gr00t_n1d7 import setup
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
import pytest

from .test_action_head import _small_config


@pytest.mark.parametrize(
    "missing_key,should_fail",
    [
        ("action_head.value_head.0.weight", False),
        ("action_head.recap_condition_embedding.weight", False),
        ("action_head.state_encoder.layer.weight", True),
    ],
)
def test_recap_setup_allows_only_new_parameters(monkeypatch, tmp_path, missing_key, should_fail):
    config = get_default_config()
    config.model = _small_config(recap_enabled=True, use_training_time_rtc=True, rtc_max_delay=2)
    config.training.start_from_checkpoint = "base"
    model = Gr00tN1d7ActionHead(config.model)
    loader = Mock(return_value=(model, {"missing_keys": [missing_key]}))
    monkeypatch.setattr(setup.AutoModel, "from_pretrained", loader)
    monkeypatch.setattr(setup, "run_or_wait_on_rank0", lambda **kwargs: nullcontext(True))
    pipeline = setup.Gr00tN1d7Pipeline(config, tmp_path)
    if should_fail:
        with pytest.raises(RuntimeError, match="Checkpoint weight mismatch"):
            pipeline._create_model()
    else:
        assert pipeline._create_model() is model
    assert loader.call_args.kwargs["recap_enabled"] is True
    assert loader.call_args.kwargs["use_training_time_rtc"] is True
    assert loader.call_args.kwargs["rtc_max_delay"] == 2
