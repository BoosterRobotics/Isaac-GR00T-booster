from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from gr00t.experiment.trainer import (
    DatasetCycleReloadCallback,
    Gr00tTrainer,
    _CycleReloadDataLoader,
    _reload_dataset_on_all_ranks,
    _resolve_ready_cycle,
)
import pytest
import torch
from transformers.trainer_callback import TrainerControl


def _make_cycle(cycles_root: Path, name: str) -> Path:
    cycle = cycles_root / name
    meta = cycle / "meta"
    meta.mkdir(parents=True)
    for filename in ("info.json", "episodes.jsonl", "tasks.jsonl", "stats.json"):
        (meta / filename).write_text("{}\n", encoding="utf-8")
    (cycle / "READY").write_text("{}\n", encoding="utf-8")
    return cycle


def test_cycle_callback_reloads_at_check_boundary_and_only_stops_data_epoch(tmp_path):
    cycles_root = tmp_path / "cycles"
    old_cycle = _make_cycle(cycles_root, "cycle_000000")
    new_cycle = _make_cycle(cycles_root, "cycle_000001")
    (cycles_root / "LATEST").write_text("cycle_000000\n", encoding="utf-8")

    dataset = MagicMock()
    dataset.current_dataset_path = old_cycle.resolve()
    callback = DatasetCycleReloadCallback(dataset, cycles_root, check_steps=500)

    control = TrainerControl()
    callback.on_step_end(None, SimpleNamespace(global_step=499), control)
    dataset.reload_single_dataset.assert_not_called()

    (cycles_root / "LATEST").write_text("cycle_000001\n", encoding="utf-8")
    callback.on_step_end(None, SimpleNamespace(global_step=500), control)

    dataset.reload_single_dataset.assert_called_once_with(new_cycle.resolve(), global_step=500)
    assert control.should_epoch_stop
    assert not control.should_training_stop
    assert callback.active_cycle == new_cycle.resolve()


def test_resolve_ready_cycle_rejects_incomplete_target(tmp_path):
    cycles_root = tmp_path / "cycles"
    cycles_root.mkdir()
    (cycles_root / "cycle_000000").mkdir()
    (cycles_root / "LATEST").write_text("cycle_000000\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="not complete"):
        _resolve_ready_cycle(cycles_root)


def test_single_rank_reload_failure_is_not_silenced(tmp_path):
    dataset = MagicMock()
    dataset.reload_single_dataset.side_effect = ValueError("bad cycle")

    with pytest.raises(RuntimeError, match="bad cycle"):
        _reload_dataset_on_all_ranks(dataset, tmp_path, global_step=500)


def test_dynamic_cycle_dataloader_disables_persistent_workers():
    class TinyDataset(torch.utils.data.IterableDataset):
        seed = 7

        def __iter__(self):
            yield {"value": 1}

        def reset_seed(self, seed):
            self.seed = seed

    trainer = object.__new__(Gr00tTrainer)
    trainer.args = SimpleNamespace(
        ignore_data_skip=False,
        dataloader_num_workers=2,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
    )
    trainer.state = SimpleNamespace(global_step=0)
    trainer.train_dataset = TinyDataset()
    trainer.data_collator = lambda samples: samples
    trainer._train_batch_size = 1
    trainer.dataset_cycle_root = Path("/cycles")
    trainer.multiprocessing_context = "fork"

    dataloader = Gr00tTrainer.get_train_dataloader(trainer)

    assert isinstance(dataloader, _CycleReloadDataLoader)
    assert dataloader.num_workers == 2
    assert not dataloader.persistent_workers


def test_cycle_dataloader_retires_previous_iterator_before_restarting():
    dataset = torch.utils.data.TensorDataset(torch.tensor([1]))
    dataloader = _CycleReloadDataLoader(dataset, batch_size=1, num_workers=0)
    previous_iterator = MagicMock()
    dataloader._cycle_active_iterator = previous_iterator

    current_iterator = iter(dataloader)

    previous_iterator._shutdown_workers.assert_called_once_with()
    assert dataloader._cycle_active_iterator is current_iterator
