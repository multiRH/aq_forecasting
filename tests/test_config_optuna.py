import json

import numpy as np
import optuna
import pytest
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from aq_forecasting.training import hyperparameter_optuna as hpo
from aq_forecasting.utils.config import ConfigHandler

REPO_CONFIG = "configs/config.yaml"


def test_repository_config_loads_with_all_sections():
    config = ConfigHandler(REPO_CONFIG, argv=[])
    for section in ["pipeline", "prepare", "data", "preprocessing", "model", "training", "optuna"]:
        assert config.get_section(section), section
    assert set(config.get("optuna.search_space")) >= hpo.REQUIRED_SEARCH_PARAMETERS


def test_cli_overrides_are_parsed_as_yaml():
    config = ConfigHandler(
        REPO_CONFIG,
        argv=["--station", "PGB", "--optuna.n_trials", "3", "--prepare.stations", "[A, B]"],
    )
    assert config.get("data.station") == "PGB"
    assert config.get("optuna.n_trials") == 3
    assert config.get("prepare.stations") == ["A", "B"]


def test_get_update_and_save_round_trip(tmp_path):
    config = ConfigHandler(REPO_CONFIG, argv=[])
    config.update("new.nested.key", 5)
    assert config.get("new.nested.key") == 5
    assert config.get("missing.key", "default") == "default"
    out = tmp_path / "saved.yaml"
    config.save(str(out))
    assert yaml.safe_load(out.read_text(encoding="utf-8"))["new"]["nested"]["key"] == 5


def test_best_params_file_in_reader_format_is_applied(tmp_path):
    path = tmp_path / "best.json"
    path.write_text(
        json.dumps({"station": "UTEC", "best_parameters": {"hidden_size": 32, "scaler": "robust"}}),
        encoding="utf-8",
    )
    config = ConfigHandler(REPO_CONFIG, argv=["--best-params", str(path)])
    assert config.get("model.hidden_size") == 32
    assert config.get("preprocessing.scaler_type") == "robust"


@pytest.mark.xfail(strict=True, reason="Known bug H6: Optuna writes a flat JSON the reader rejects")
def test_best_params_file_written_by_optuna_is_accepted(tmp_path):
    path = tmp_path / "best_params_UTEC.json"
    path.write_text(json.dumps({"hidden_size": 32}), encoding="utf-8")  # as written by hpo.main
    ConfigHandler(REPO_CONFIG, argv=["--best-params", str(path)])


def test_suggest_trial_params_follows_the_search_space():
    space = ConfigHandler(REPO_CONFIG, argv=[]).get("optuna.search_space")
    fixed = {
        "model_type": "BaseLSTM", "hidden_size": 32, "num_layers": 1, "dropout": 0.1,
        "batch_size": 32, "learning_rate": 1e-3, "weight_decay": 1e-5,
        "use_reduce_on_plateau": True, "scheduler_factor": 0.5, "scheduler_patience": 3,
        "early_stopping_patience": 5, "num_epochs": 20, "input_sequence_length": 12,
        "scaler": "standard", "scheduler_min_lr": 1e-8, "grad_clip_max_norm": 1.0,
    }  # fmt: skip
    assert hpo.suggest_trial_params(optuna.trial.FixedTrial(fixed), space) == fixed
    with pytest.raises(ValueError, match="Missing Optuna search-space parameters"):
        hpo.suggest_trial_params(optuna.trial.FixedTrial(fixed), {"dropout": space["dropout"]})


def test_build_and_evaluate_model():
    params = {"model_type": "BaseLSTM", "hidden_size": 8, "num_layers": 1, "dropout": 0.0}
    model = hpo.build_model(params, input_size=3, output_size=4, device=torch.device("cpu"))
    loader = DataLoader(TensorDataset(torch.randn(10, 6, 3), torch.randn(10, 4)), batch_size=4)
    metrics = hpo.evaluate_model(model, loader, torch.device("cpu"), torch.nn.MSELoss())
    assert set(metrics) == {"loss", "r2", "rmse", "mae"}
    assert np.isfinite(list(metrics.values())).all()
