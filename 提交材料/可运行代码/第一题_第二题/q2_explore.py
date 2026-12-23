# -*- coding: utf-8 -*-
"""Explore PVOD station00 and test-window weather conditions for Q2 scenario design."""
from pathlib import Path
import sys
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXP = ROOT / "packages" / "energy-expert"
if not EXP.exists():
    EXP = ROOT / "Wanxiang" / "packages" / "energy-expert"
RES = HERE / "结果"
RES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "examples"))
from pvod_split_pipeline import load_station

frame = load_station(str(EXP / "dataset" / "PVOD" / "station00.csv"))
print("rows:", len(frame), "range:", frame.ds.min(), "->", frame.ds.max())
print("columns:", list(frame.columns))
print(frame[["y", "nwp_globalirrad", "lmd_totalirrad", "nwp_temperature", "lmd_temperature"]].describe().round(2).to_string())
print("missing:", frame.isna().sum().to_dict())
print("time step freq unique:", frame.ds.diff().value_counts().head(3).to_dict())

# daily stats by calendar date for intuition
f = frame.copy(); f["date"] = f.ds.dt.normalize()
d = f.groupby("date").agg(y_sum=("y", "sum"), y_max=("y", "max"),
                          lmd_mean=("lmd_totalirrad", "mean"), lmd_max=("lmd_totalirrad", "max"),
                          nwp_mean=("nwp_globalirrad", "mean"), nwp_max=("nwp_globalirrad", "max"),
                          lmd_diff=("lmd_diffuseirrad", "mean")).reset_index()
day = f[f.lmd_totalirrad > 20].copy()
cv = day.groupby("date").lmd_totalirrad.agg(lambda x: x.std() / max(x.mean(), 1e-6)).rename("lmd_cv")
d = d.merge(cv, on="date")
nw = f[f.nwp_globalirrad > 20].copy()
cvn = nw.groupby("date").nwp_globalirrad.agg(lambda x: x.std() / max(x.mean(), 1e-6)).rename("nwp_cv")
d = d.merge(cvn, on="date")
d["bias"] = (d.nwp_max - d.lmd_max) / d.lmd_max.clip(lower=1)
print("\nmonthly summary:")
d["month"] = d.date.dt.month
print(d.groupby("month")[["y_sum", "lmd_max", "nwp_max", "lmd_cv", "bias"]].mean().round(2).to_string())
print("\nlmd_cv quantiles:", np.round(d.lmd_cv.quantile([0, .1, .25, .5, .75, .9, 1]).to_numpy(), 3))
print("bias quantiles:", np.round(d.bias.quantile([0, .1, .25, .5, .75, .9, 1]).to_numpy(), 3))
d.to_csv(RES / "q2_daily_pvod.csv", index=False)

# test origins from q1 outputs
q1 = EXP / "outputs" / "pvod_models" / "test_comparison_forecasts.csv"
fc = pd.read_csv(q1, parse_dates=["ds", "origin"])
origins = sorted(fc.origin.unique())
print("\nn origins:", len(origins), "first", origins[0], "last", origins[-1])
rows = []
raw = frame.set_index("ds")
for o in origins:
    sub = fc[(fc.origin == o) & (fc.model == "AutoRidge")].sort_values("lead")
    ds = sub.ds.to_numpy()
    g = raw.reindex(ds)
    l = g.lmd_totalirrad.to_numpy(); n = g.nwp_globalirrad.to_numpy(); y = g.y.to_numpy()
    m = l > 10
    cv = l[m].std() / max(l[m].mean(), 1e-6) if m.any() else np.nan
    bias = (n.sum() - l.sum()) / max(l.sum(), 1e-6)
    # max 15-min ramp normalized
    ramp = np.abs(np.diff(l)).max() / max(l.max(), 1e-6) if l.max() > 0 else np.nan
    rows.append(dict(origin=o, lmd_sum=l.sum(), nwp_sum=n.sum(), lmd_max=l.max(), nwp_max=n.max(),
                     lmd_cv=cv, bias=bias, ramp=ramp, y_sum=y.sum(), y_max=y.max()))
w = pd.DataFrame(rows)
print("\ntest window weather stats:\n", w.describe().round(3).to_string())
print("\nper origin:")
print(w.round(2).to_string(index=False))
w.to_csv(RES / "q2_test_window_weather.csv", index=False)