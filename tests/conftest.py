import os

import numpy as np
import pandas as pd
import pytest

# Tests run without network access: no MLflow usage telemetry, no agent hints.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["DO_NOT_TRACK"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
# Plots render off-screen: plt.show() in the moved training code must not open windows.
os.environ["MPLBACKEND"] = "Agg"


@pytest.fixture
def station_frame():
    """Synthetic 15-min station data with a daily CO2 cycle (no real data)."""
    index = pd.date_range("2025-07-01", periods=4 * 24 * 6, freq="15min", name="Timestamp")
    hours = np.arange(len(index)) / 4
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "TEM": 22 + np.sin(2 * np.pi * hours / 24) + rng.normal(0, 0.1, len(index)),
            "HUM": 45 + 5 * np.cos(2 * np.pi * hours / 24) + rng.normal(0, 0.5, len(index)),
            "VOC": 100 + 10 * np.sin(2 * np.pi * hours / 12) + rng.normal(0, 1, len(index)),
            "CO2": 600 + 200 * np.sin(2 * np.pi * hours / 24) ** 2 + rng.normal(0, 5, len(index)),
        },
        index=index,
    )


@pytest.fixture(scope="module")
def tracking(tmp_path_factory):
    """One SQLite MLflow tracking store per test module (creating it takes seconds; no
    server). Artifacts go to its folder, which is the working directory. Tests in a module
    use distinct registered model names."""
    import mlflow
    import mlflow.tracking.fluent

    def forget_experiment():
        # set_experiment (e.g. in train.main) keeps the id globally and in the environment;
        # the next module's new store would not know it ("No Experiment with id=1").
        mlflow.tracking.fluent._active_experiment_id = None
        os.environ.pop("MLFLOW_EXPERIMENT_ID", None)

    folder = tmp_path_factory.mktemp("mlflow")
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(folder)
        forget_experiment()
        mlflow.set_tracking_uri(f"sqlite:///{(folder / 'mlflow.db').as_posix()}")
        yield folder
        mlflow.set_tracking_uri(None)
        forget_experiment()
