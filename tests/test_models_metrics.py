import numpy as np
import pytest
import torch

from aq_forecasting.evaluation.metrics import calculate_horizon_metrics
from aq_forecasting.modelzoo.lstm import AttentionLSTM, BaseLSTM
from aq_forecasting.modelzoo.model_factory import EarlyStopping, ModelFactory


@pytest.mark.parametrize("model_cls", [BaseLSTM, AttentionLSTM])
def test_models_forecast_all_horizons(model_cls):
    torch.manual_seed(0)
    model = model_cls(input_size=3, hidden_size=16, num_layers=2, output_size=12, dropout=0.1)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(5, 24, 3))
    assert tuple(out.shape) == (5, 12)


def test_model_factory_creates_lstm():
    model = ModelFactory.create_model("lstm", {"input_size": 2, "output_size": 3})
    assert isinstance(model, BaseLSTM)
    with pytest.raises(ValueError):
        ModelFactory.create_model("transformer", {})


def test_early_stopping_counts_epochs_without_improvement():
    stopper = EarlyStopping(patience=2)
    for loss in [1.0, 0.9, 0.95, 0.94]:
        stopper(loss)
    assert stopper.early_stop and stopper.best_loss == 0.9


def test_horizon_metrics_perfect_and_constant_shift():
    truths = np.arange(20, dtype=float).reshape(10, 2) + 1
    metrics = calculate_horizon_metrics(truths, truths)
    assert metrics["RMSE"] == [0, 0] and metrics["R2"] == [1, 1]
    shifted = calculate_horizon_metrics(truths + 2, truths)
    assert shifted["MAE"] == pytest.approx([2, 2])
    with pytest.raises(ValueError, match="Shape mismatch"):
        calculate_horizon_metrics(truths, truths[:, :1])
