# -*- coding: utf-8 -*-
"""Q2: scenario comparison tables + error-by-lead + high-error period diagnostics/plots."""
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
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "examples"))
from pvod_split_pipeline import load_station

OUT = HERE / "结果"
FIG = OUT
OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

run_dir = OUT / "q2_run"
fc = pd.read_csv(run_dir / "test_comparison_forecasts.csv", parse_dates=["ds", "origin"])
methods = [m for m in fc.model.unique() if "Ensemble" not in m]
print("methods:", methods)
print("rows:", len(fc), "origins:", fc.origin.nunique())

frame = load_station(str(EXP / "dataset" / "PVOD" / "station00.csv"))
raw = frame.set_index("ds")

# ---- per-origin weather features over the 96-slot forecast window ----
feats = []
for o in sorted(fc.origin.unique()):
    ds = fc[(fc.origin == o) & (fc.model == methods[0])].sort_values("lead").ds.to_numpy()
    g = raw.reindex(ds)
    l = g.lmd_totalirrad.to_numpy(); n = g.nwp_globalirrad.to_numpy(); y = g.y.to_numpy()
    m = l > 20
    cv = l[m].std() / max(l[m].mean(), 1e-6) if m.any() else np.nan
    cn = n[n > 20].std() / max(n[n > 20].mean(), 1e-6) if (n > 20).any() else np.nan
    bias = (n.sum() - l.sum()) / max(l.sum(), 1e-6)
    ramp = np.abs(np.diff(l)).max() / max(l.max(), 1e-6) if l.max() > 0 else np.nan
    feats.append(dict(origin=o, lmd_sum=l.sum(), nwp_sum=n.sum(), lmd_max=l.max(), nwp_max=n.max(),
                      lmd_cv=cv, nwp_cv=cn, bias=bias, abs_bias=abs(bias), ramp=ramp, y_sum=y.sum(), y_max=y.max()))
W = pd.DataFrame(feats)
W.to_csv(OUT / "q2_test_origin_weather.csv", index=False)
print("\nweather feature quantiles:\n", W[["lmd_cv", "abs_bias", "ramp", "lmd_sum"]].quantile([0, .25, .5, .75, 1]).round(3).to_string())

# attach origin features to forecasts
fc = fc.merge(W, on="origin", how="left")


def table_by(df, by_col, groups, metrics_label):
    """df: forecast subset with columns model, absolute_error, squared_error, y."""
    rows = []
    for gname, mask in groups.items():
        sub = df[mask]
        for m in methods:
            s = sub[sub.model == m]
            if len(s) == 0:
                continue
            mae = s.absolute_error.mean(); rmse = np.sqrt(s.squared_error.mean())
            rows.append(dict(scenario=gname, model=m, n_points=len(s), n_origins=s.origin.nunique(),
                             MAE=mae, RMSE=rmse, nMAE_pct=mae / s.y.mean() * 100))
    t = pd.DataFrame(rows)
    print(f"\n=== {metrics_label} ===")
    for sc, g in t.groupby("scenario", sort=False):
        print(f"-- {sc} --")
        print(g.round(4).to_string(index=False))
    return t


# Scenario 1: weather variability (lmd_cv median split)
med_cv = W.lmd_cv.median()
g1 = {"天气稳定(CV<=中位数)": fc.lmd_cv <= med_cv, "天气波动(CV>中位数)": fc.lmd_cv > med_cv}
t1 = table_by(fc, "lmd_cv", g1, f"Scenario 1 天气波动性 (median CV={med_cv:.3f})")
t1.to_csv(OUT / "q2_scenario_weather_cv.csv", index=False)

# Scenario 2: NWP bias magnitude (median split of |bias|)
med_b = W.abs_bias.median()
g2 = {"NWP预报较准(|bias|<=中位数)": fc.abs_bias <= med_b, "NWP预报偏差大(|bias|>中位数)": fc.abs_bias > med_b}
t2 = table_by(fc, "abs_bias", g2, f"Scenario 2 NWP预报偏差 (median |bias|={med_b:.3f})")
t2.to_csv(OUT / "q2_scenario_nwp_bias.csv", index=False)

# Scenario 3: forecast lead quartiles (预测提前期)
lead_bins = {"1-24(0-6h)": (1, 24), "25-48(6-12h)": (25, 48), "49-72(12-18h)": (49, 72), "73-96(18-24h)": (73, 96)}
g3 = {k: (fc.lead >= a) & (fc.lead <= b) for k, (a, b) in lead_bins.items()}
t3 = table_by(fc, "lead", g3, "Scenario 3 预测提前期")
t3.to_csv(OUT / "q2_scenario_lead.csv", index=False)

# Scenario 4: output level (y_sum median)
med_y = W.y_sum.median()
g4 = {"高出力日(y_sum>中位数)": fc.y_sum > med_y, "低出力日(y_sum<=中位数)": fc.y_sum <= med_y}
t4 = table_by(fc, "y_sum", g4, f"Scenario 4 出力水平 (median y_sum={med_y:.1f})")
t4.to_csv(OUT / "q2_scenario_output_level.csv", index=False)

# ---- per-origin error table ----
piv = fc[fc.model.isin(methods)].groupby(["origin", "model"]).absolute_error.mean().unstack()
piv["mean_all"] = piv.mean(1)
piv = piv.join(W.set_index("origin")[["lmd_cv", "bias", "ramp", "lmd_sum", "nwp_sum"]])
piv.to_csv(OUT / "q2_per_origin_mae.csv")
print("\nTop 8 high-error origins (mean MAE across methods):")
print(piv.sort_values("mean_all", ascending=False).head(8).round(3).to_string())

# ---- error by lead (aggregated in 8 blocks of 12 leads) ----
fc["lead_block"] = ((fc.lead - 1) // 12 + 1)
lb = fc[fc.model.isin(methods)].groupby(["lead_block", "model"]).absolute_error.mean().unstack()
lb.to_csv(OUT / "q2_mae_by_lead_block.csv")
print("\nMAE by 12-lead block:\n", lb.round(3).to_string())

# plot MAE vs lead (smoothed by 12-lead blocks) for all methods
fig, ax = plt.subplots(figsize=(9, 4.2))
x = [f"{int((b-1)*12)}-{int(b*12)}" for b in lb.index]
for m in methods:
    ax.plot(range(1, len(lb) + 1), lb[m].to_numpy(), marker="o", label=m)
ax.set_xticks(range(1, len(lb) + 1)); ax.set_xticklabels(x)
ax.set_xlabel("Forecast lead (15-min steps)"); ax.set_ylabel("MAE")
ax.set_title("Q2 test: MAE by forecast lead block (12 steps = 3h)")
ax.grid(alpha=0.25); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "q2_mae_by_lead.png", dpi=160); plt.close()

# ---- high-error window plot: top-1 origin + one NWP-bias extreme ----
def plot_origin(origin, fname):
    win = fc[(fc.origin == origin)]
    truth = win[win.model == methods[0]].sort_values("lead")[["ds", "y"]]
    ds = truth.ds.to_numpy()
    g = raw.reindex(ds)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]})
    ax = axes[0]
    ax.plot(ds, g.lmd_totalirrad.to_numpy(), label="lmd_totalirrad (actual)", color="tab:green", lw=1.6)
    ax.plot(ds, g.nwp_globalirrad.to_numpy(), label="nwp_globalirrad (forecast)", color="tab:orange", lw=1.4)
    ax.set_ylabel("Irradiance"); ax.legend(loc="upper left", fontsize=9); ax.grid(alpha=0.25)
    row = W[W.origin == origin].iloc[0]
    ax.set_title(f"High-error window: origin {origin} -> power {truth.ds.iloc[0].date()}"
                 f" | lmd_cv={row.lmd_cv:.2f}, bias={row.bias:+.2f}, ramp={row.ramp:.2f}")
    ax2 = axes[1]
    ax2.plot(ds, truth.y.to_numpy(), color="black", ls="--", lw=1.9, label="Actual power")
    colors = {"SeasonalNaive": "#e07b39", "AutoRidge": "#1f77b4", "AutoLGBM": "#2ca02c", "AutoXGBoost": "#9467bd"}
    for m in methods:
        s = win[win.model == m].sort_values("lead")
        ax2.plot(s.ds, s.y_pred, color=colors.get(m, None), lw=1.4, label=m)
    ax2.set_ylabel("Power"); ax2.grid(alpha=0.25); ax2.legend(loc="upper left", ncol=3, fontsize=9)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    plt.tight_layout(); plt.savefig(FIG / fname, dpi=160); plt.close()
    print("\nwindow", origin, "MAE per model:")
    print(win[win.model.isin(methods)].groupby("model").absolute_error.mean().round(4).to_string())


top_origin = piv.sort_values("mean_all", ascending=False).index[0]
plot_origin(top_origin, "q2_high_error_window.png")
# also the origin with largest |bias|
extreme_bias_origin = W.iloc[W.abs_bias.argmax()].origin
plot_origin(extreme_bias_origin, "q2_extreme_bias_window.png")
print("\nsaved analysis outputs to", OUT)