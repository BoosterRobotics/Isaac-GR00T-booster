from gr00t.configs.base_config import Config
from gr00t.configs.data.data_config import SingleDatasetConfig
from gr00t.configs.finetune_config import FinetuneConfig
from gr00t.configs.training.training_config import TrainingConfig
import pytest


def _finetune(**overrides):
    values = {
        "base_model_path": "/model",
        "dataset_path": "/dataset",
        "embodiment_tag": "BOOSTER_T2_MOTION_COMMAND",
    }
    values.update(overrides)
    return FinetuneConfig(**values)


def test_finetune_accepts_aligned_cycle_and_deployment_intervals():
    config = _finetune(
        save_steps=20_000,
        deploy_checkpoint_steps=100_000,
        dataset_cycle_root="/cycles",
        dataset_cycle_check_steps=500,
    )
    assert config.deploy_checkpoint_steps == 100_000


def test_deployment_interval_must_align_with_resumable_save():
    with pytest.raises(ValueError, match="divisible by save_steps"):
        TrainingConfig(save_steps=20_000, deploy_checkpoint_steps=90_000)
    with pytest.raises(ValueError, match="divisible by save_steps"):
        _finetune(save_steps=20_000, deploy_checkpoint_steps=90_000)


def test_dynamic_cycle_requires_one_dataset_path():
    config = Config()
    config.data.dataset_cycle_root = "/cycles"
    config.data.datasets = [
        SingleDatasetConfig(
            dataset_paths=["/dataset-a", "/dataset-b"],
            embodiment_tag="booster_t2_motion_command",
        )
    ]
    with pytest.raises(ValueError, match="exactly one"):
        config.validate()
