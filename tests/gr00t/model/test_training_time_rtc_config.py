"""Regression tests for forwarding training-time RTC into pretrained models."""

import json
from types import SimpleNamespace
from unittest.mock import patch

from gr00t.configs.base_config import get_default_config
from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.gr00t_n1d7 import setup as gr00t_setup_module


def test_pretrained_model_receives_training_time_rtc_config(tmp_path):
    config = get_default_config()
    config.training.start_from_checkpoint = str(tmp_path / "base-checkpoint")
    config.model.use_training_time_rtc = True
    config.model.rtc_max_delay = 8
    config.model.rtc_mask_loss = False

    captured_kwargs = {}

    def fake_from_pretrained(*args, **kwargs):
        captured_kwargs.update(kwargs)
        loaded_config = Gr00tN1d7Config()
        for key in ("use_training_time_rtc", "rtc_max_delay", "rtc_mask_loss"):
            if key in kwargs:
                setattr(loaded_config, key, kwargs[key])

        model = SimpleNamespace(
            config=loaded_config,
            action_head=SimpleNamespace(
                mask_token=None,
                expand_state_history=lambda _: None,
            ),
            parameters=lambda: [SimpleNamespace(numel=lambda: 1, requires_grad=True)],
        )
        loading_info = {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": []}
        return model, loading_info

    pipeline = gr00t_setup_module.Gr00tN1d7Pipeline(config, tmp_path)
    with patch.object(
        gr00t_setup_module.AutoModel,
        "from_pretrained",
        side_effect=fake_from_pretrained,
    ):
        pipeline._create_model()

    assert captured_kwargs["use_training_time_rtc"] is True
    assert captured_kwargs["rtc_max_delay"] == 8
    assert captured_kwargs["rtc_mask_loss"] is False

    saved_config = json.loads((tmp_path / "final_model_config.json").read_text())
    assert saved_config["use_training_time_rtc"] is True
    assert saved_config["rtc_max_delay"] == 8
    assert saved_config["rtc_mask_loss"] is False
