# -*- coding: utf-8 -*-
"""Q2: continuous 4-day high-error period plot (origins 2019-06-03..06-06)."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXP = ROOT / "packages" / "energy-expert"
if not EXP.exists():
    EXP = ROOT / "Wanxiang" / "packages" / "energy-expert"
RES = HERE / "结果"
FIG = RES
RES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(EXP / "examples"))
from pvod_split_pipeline import load_station

fc = pd.read_csv(RES / "q2_run" / "test_comparison_forecasts.csv", parse_dates=["ds", "origin"])
origins = [pd.Timestamp(f"2019-06-0{d} 17:30:00") for d in (3, 4, 5, 6)]
methods = ["AutoRidge", "SeasonalNaive", "AutoLGBM", "AutoXGBoost"]
colors = {"SeasonalNaive": "#e07b39", "AutoRidge": "#1f77b4", "AutoLGBM": "#2ca02c", "AutoXGBoost": "#9467bd"}

sub = fc[fc.origin.isin(origins)]
piv = sub.pivot_table(index="ds", columns="model", values="y_pred", aggfunc="first")
truth = sub[sub.model == "AutoRidge"].sort_values("ds").set_index("ds")["y"]
frame = load_station(str(EXP / "dataset" / "PVOD" / "station00.csv")).set_index("ds")

fig, axes = plt.subplots(2, 1, figsize=(12, 6.8), sharex=True, gridspec_kw={"height_ratios": [1, 1.25]})
ax = axes[0]
ax.plot(truth.index, frame.reindex(truth.index).lmd_totalirrad.to_numpy(), color="tab:green", lw=1.5, label="lmd_totalirrad (actual)")
ax.plot(truth.index, frame.reindex(truth.index).nwp_globalirrad.to_numpy(), color="tab:orange", lw=1.2, label="nwp_globalirrad (forecast)")
ax.set_ylabel("Irradiance"); ax.legend(loc="upper left", fontsize=9); ax.grid(alpha=0.25)
ax.set_title("High-error period 2019-06-03 ~ 2019-06-06: actual vs NWP irradiance and power forecasts")
ax2 = axes[1]
ax2.plot(truth.index, truth.to_numpy(), color="black", ls="--", lw=1.8, label="Actual power")
for m in methods:
    ax2.plot(piv.index, piv[m].to_numpy(), color=colors[m], lw=1.4, label=m)
for o in origins:
    ax2.axvline(o, color="0.6", ls=":", lw=0.9)
ax2.set_ylabel("Power"); ax2.grid(alpha=0.25); ax2.legend(loc="upper left", ncol=3, fontsize=9)
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
plt.tight_layout(); plt.savefig(FIG / "q2_period_2019-06-03_to_06-06.png", dpi=160); plt.close()

print("period per-origin MAE:")
print(sub[sub.model.isin(methods)].groupby(["origin", "model"]).absolute_error.mean().unstack().round(3).to_string())
print("period mean MAE:", sub[sub.model.isin(methods)].groupby("model").absolute_error.mean().round(3).to_dict())
print("saved q2_period_2019-06-03_to_06-06.png")