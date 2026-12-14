from types import SimpleNamespace

from gr00t.experiment.trainer import Gr00tTrainer
import torch


def test_trainer_writes_masked_per_episode_action_loss(tmp_path, monkeypatch):
    trainer = object.__new__(Gr00tTrainer)
    trainer._episode_loss_dir = tmp_path
    trainer._episode_loss_sample_every = 1
    trainer._episode_loss_flush_every = 5
    trainer._episode_loss_accumulator = {}
    trainer.model = SimpleNamespace(training=True)
    trainer.state = SimpleNamespace(global_step=5)
    trainer.args = SimpleNamespace(local_rank=-1)
    monkeypatch.delenv("RANK", raising=False)

    action_loss = torch.tensor(
        [
            [[2.0, 0.0], [4.0, 0.0]],
            [[3.0, 6.0], [0.0, 0.0]],
        ]
    )
    action_mask = torch.tensor(
        [
            [[1.0, 0.0], [1.0, 0.0]],
            [[1.0, 1.0], [0.0, 0.0]],
        ]
    )
    trainer._record_episode_losses(
        {"inputs": {"feedback_id": torch.tensor([101, 202])}},
        {"action_loss": action_loss, "action_mask": action_mask},
    )

    rows = (tmp_path / "rank_000.jsonl").read_text(encoding="utf-8").splitlines()
    assert rows == [
        '{"feedback_id":101,"global_step":5,"loss_sum":3,"sample_count":1,"rank":0}',
        '{"feedback_id":202,"global_step":5,"loss_sum":4.5,"sample_count":1,"rank":0}',
    ]
