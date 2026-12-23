# -*- coding: utf-8 -*-
"""Q2 main experiment: compare >=3 methods under the same route-B rolling pipeline.
Run with the energy-expert venv python (PYTHONPATH includes the package dir).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXP = ROOT / "packages" / "energy-expert"
if not EXP.exists():
    EXP = ROOT / "Wanxiang" / "packages" / "energy-expert"
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "examples"))

import pandas as pd
from eneygyexpert.data import ForecastData
from eneygyexpert.pipeline import train_validation_test
from eneygyexpert.rolling_models import create_model
from eneygyexpert.rolling_models.report import save_pipeline_result
from pvod_split_pipeline import load_station

frame = load_station(str(EXP / "dataset" / "PVOD" / "station00.csv"))
if "unique_id" not in frame:
    frame["unique_id"] = "PVOD"
historical = tuple(c for c in frame if c.startswith("lmd_"))
future = tuple(c for c in frame if c.startswith("nwp_"))
data = ForecastData(
    frame, "15min",
    historical_covariate_cols=historical + future,
    future_covariate_cols=future,
    future_covariates=frame[["unique_id", "ds", *future]] if future else None,
)

MODEL_NAMES = ["SeasonalNaive", "AutoRidge", "AutoLGBM", "AutoXGBoost"]
models = []
for name in MODEL_NAMES:
    kwargs = {}
    if name in ("AutoLinearRegression", "AutoRidge", "AutoLasso", "AutoElasticNet",
                "AutoRandomForest", "AutoLGBM", "AutoXGBoost", "AutoCatboost"):
        kwargs.update(context_length=672, num_samples=3)
    models.append(create_model(name, h=96, season_length=96, **kwargs))

result = train_validation_test(
    data, models, h=96, step_size=96, seasonality=96, top_k=len(models),
)
RES = HERE / "结果"
(RES / "q2_run").mkdir(parents=True, exist_ok=True)
out = save_pipeline_result(result, str(RES / "q2_run"))
print("Boundaries:", result.boundaries)
print("Inner windows:", result.inner_n_windows)
print("=== Validation leaderboard ===")
print(result.leaderboard.to_string(index=False))
print("Selected models:", result.selected_models)
print("=== Test comparison ===")
print(pd.concat([r.summary for r in result.test_results.values()]).to_string(index=False))
print("Reports:", out)
print("tuning logs:", {k: [getattr(d, "best_config", None) for d in v] for k, v in result.tuning_logs.items()})