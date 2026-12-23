# -*- coding: utf-8 -*-
"""Q3 report analysis: official per-case errors & monthly fold metrics with final solution.py."""
from pathlib import Path
import sys, importlib.util
import numpy as np, pandas as pd

ROOT = Path(r"D:\5th semester\随机过程\final")
sys.path.insert(0, str(ROOT / "实验代码" / "q3"))
from q3_lab import load_train, official_split, make_block_cases, score

SOL_DIR = ROOT / "提交材料" / "可运行代码" / "第三题"
spec = importlib.util.spec_from_file_location("sol_mod", SOL_DIR / "solution.py")
sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)

tr = load_train()
out_dir = ROOT / "实验结果" / "q3_analysis"
out_dir.mkdir(parents=True, exist_ok=True)


def fit_orig(train):
    m = {}
    for s, g in train.groupby("site"):
        x = g.nwp_ghi.to_numpy() / 1000
        y = (g.power_mw / g.capacity_mw).to_numpy()
        m[s] = (x @ y) / (x @ x + 1.0)
    return m


def pred_orig(m, f):
    s = f.site.iloc[0]
    return np.clip(m[s] * f.nwp_ghi.to_numpy() / 1000, 0, 1) * f.capacity_mw.to_numpy()


def run_sol(train, cases):
    mdl = sol.fit(train)
    return [sol.predict(mdl, h.copy(), f.copy()) for cid, h, f in cases]


fit_df, cases, truth = official_split(tr)
cids = [c[0] for c in cases]
naive_pred = [h.power_mw.to_numpy()[-96:] for cid, h, f in cases]
orig_m = fit_orig(fit_df)
orig_pred = [pred_orig(orig_m, f) for cid, h, f in cases]
sol_pred = run_sol(fit_df, cases)

rows = []
for i, cid in enumerate(cids):
    seg = truth.iloc[i * 96:(i + 1) * 96]
    rows.append(dict(case=cid, day=str(seg.time.iloc[0].date()),
                     naive=score(naive_pred[i], seg), orig_solution=score(orig_pred[i], seg),
                     new_solution=score(sol_pred[i], seg)))
case_df = pd.DataFrame(rows)
print("=== official validation per-case nMAE (%) ===")
print(case_df.round(3).to_string(index=False))
print("means:", case_df[["naive", "orig_solution", "new_solution"]].mean().round(4).to_dict())
case_df.to_csv(out_dir / "q3_official_cases.csv", index=False)

fold_rows = []
for mo in range(4, 13):
    fitm = tr[tr.time < pd.Timestamp(2025, mo, 1)]
    c, t = make_block_cases(tr, [pd.Timestamp(2025, mo, dd) for dd in (8, 16, 24)])
    np_ = [h.power_mw.to_numpy()[-96:] for cid, h, f in c]
    om = fit_orig(fitm)
    op = [pred_orig(om, f) for cid, h, f in c]
    sp = run_sol(fitm, c)
    fold_rows.append(dict(month=mo, naive=score(np.concatenate(np_), t),
                          orig_solution=score(np.concatenate(op), t),
                          new_solution=score(np.concatenate(sp), t)))
fold_df = pd.DataFrame(fold_rows)
print("\n=== folds (fit before month; eval days 8/16/24) ===")
print(fold_df.round(3).to_string(index=False))
print("fold means:", fold_df[["naive", "orig_solution", "new_solution"]].mean().round(4).to_dict())
fold_df.to_csv(out_dir / "q3_folds.csv", index=False)