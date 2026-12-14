from gr00t.experiment.trainer import Gr00tTrainer
from gr00t.utils.recap import compute_recap_losses
import torch
from transformers import TrainingArguments


def test_trainer_combines_policy_and_recap_value_loss(tmp_path):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(-0.5))

        def forward(self, inputs):
            return {"loss": self.weight.square(), "recap_value_pred": self.weight.expand(2)}

    model = Model()
    trainer = Gr00tTrainer(
        model=model,
        args=TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none"),
        recap_enabled=True,
        recap_value_loss_coef=0.5,
    )
    returns = torch.tensor([-1.0, 0.0])
    loss, outputs = trainer.compute_loss(
        model, {"inputs": {"recap_return": returns}}, return_outputs=True
    )
    expected, _ = compute_recap_losses(
        outputs["loss"], outputs["recap_value_pred"], returns, value_loss_coef=0.5
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert model.weight.grad is not None
    assert any("recap_value_loss" in row for row in trainer.state.log_history)
