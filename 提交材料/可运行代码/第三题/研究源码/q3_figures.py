# -*- coding: utf-8 -*-
"""Q3 report figures: good case (A01) & relative failure case (C02); state posterior diagnostics."""
from pathlib import Path
import sys, importlib.util
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

HERE = Path(__file__).resolve().parent
Q3_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from q3_lab import load_train, official_split, score
from q3_pipeline_v3 import Q3Struct

SOL_DIR = Q3_DIR
spec = importlib.util.spec_from_file_location("sol_mod", SOL_DIR / "solution.py")
sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)

OUT = Q3_DIR / "结果"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
tr = load_train()
fit_df, cases, truth = official_split(tr)
mdl = sol.fit(fit_df)


def fit_orig(train):
    m = {}
    for s, g in train.groupby("site"):
        x = g.nwp_ghi.to_numpy() / 1000; y = (g.power_mw / g.capacity_mw).to_numpy()
        m[s] = (x @ y) / (x @ x + 1.0)
    return m


om = fit_orig(fit_df)


def pred_orig(f):
    s = f.site.iloc[0]
    return np.clip(om[s] * f.nwp_ghi.to_numpy() / 1000, 0, 1) * f.capacity_mw.to_numpy()


def plot_case(idx, fname, title):
    cid, h, f = cases[idx]
    seg = truth.iloc[idx*96:(idx+1)*96]
    p_new = sol.predict(mdl, h.copy(), f.copy())
    p_old = pred_orig(f)
    p_na = h.power_mw.to_numpy()[-96:]
    ds = seg.time.to_numpy(); fs = f.sort_values("time")
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]})
    axes[0].plot(fs.time.to_numpy(), fs.nwp_ghi.to_numpy(), color="tab:orange", lw=1.4, label="nwp_ghi (forecast)")
    axes[0].plot(ds, seg.lmd_ghi.to_numpy(), color="tab:green", lw=1.5, label="lmd_ghi (actual)")
    axes[0].set_ylabel("Irradiance"); axes[0].legend(loc="upper left", fontsize=9); axes[0].grid(alpha=0.25)
    axes[0].set_title(title)
    axes[1].plot(ds, seg.power_mw.to_numpy(), color="black", ls="--", lw=1.8, label="Actual power")
    axes[1].plot(ds, p_na, color="#e07b39", lw=1.4, label="SeasonalNaive (%.2f%%)" % score(p_na, seg))
    axes[1].plot(ds, p_old, color="#7f7f7f", lw=1.4, label="Original solution (%.2f%%)" % score(p_old, seg))
    axes[1].plot(ds, p_new, color="#1f77b4", lw=1.7, label="Ours (%.2f%%)" % score(p_new, seg))
    axes[1].set_ylabel("Power (MW)"); axes[1].legend(loc="upper left", fontsize=9); axes[1].grid(alpha=0.25)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    plt.tight_layout(); plt.savefig(FIG / fname, dpi=160); plt.close()


plot_case(0, "q3_case_A01_2025-12-07.png", "Q3 validation case A01 (2025-12-07, site A): good improvement")
plot_case(9, "q3_case_C02_2025-12-15.png", "Q3 validation case C02 (2025-12-15, site C): relative failure case")

# state posterior diagnostics with final structural model
m = Q3Struct(nwp_df=2, nwp_feats="R_rough_tamp_ramp", harm_k=1, eps_l1=True, clear_l1=True,
             eps_cs=True, temp_mode="linear", joint_labels=True, joint_feats=["R"],
             clear_deg=2, clear_shrink=[0.0, 0.9, 0.8], site_trans=True, prior_scale=1.2).fit(fit_df)
rows = []
for idx in range(len(cases)):
    cid, h, f = cases[idx]
    w, prior, R = m.predict(None, h.copy(), f.copy(), return_info=True)
    seg = truth.iloc[idx*96:(idx+1)*96]
    rows.append(dict(case=cid, prior=np.round(prior, 3).tolist(), posterior=np.round(w, 3).tolist(),
                     R=round(float(R), 3), lmd_sum=int(seg.lmd_ghi.sum()), nwp_sum=int(seg.nwp_ghi.sum())))
pd.DataFrame(rows).to_csv(OUT / "q3_failure_posteriors.csv", index=False)
print("saved figures & posterior diagnostics")
for r in rows:
    print(r["case"], r["prior"], r["posterior"], r["R"], r["lmd_sum"], r["nwp_sum"])