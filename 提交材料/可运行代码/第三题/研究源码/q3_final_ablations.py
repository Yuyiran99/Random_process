# -*- coding: utf-8 -*-
"""Final Q3 ablation: official 12 cases + Apr-Dec monthly folds (days 8/16/24)."""
import sys, importlib.util
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
Q3_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from q3_lab import load_train, official_split, make_block_cases, score
from q3_pipeline_v3 import Q3Struct
from q3_pipeline_v2 import Q3Model2

spec = importlib.util.spec_from_file_location("sol_mod", Q3_DIR / "solution.py")
sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)

tr = load_train()
fit_df, cases, truth = official_split(tr)
FOLDS = []
for mo in range(4, 13):
    fitm = tr[tr.time < pd.Timestamp(2025, mo, 1)]
    c, t = make_block_cases(tr, [pd.Timestamp(2025, mo, dd) for dd in (8, 16, 24)])
    FOLDS.append((mo, fitm, c, t))

STRUCT_FULL = dict(nwp_df=2, nwp_feats="R_rough_tamp_ramp", harm_k=1, eps_l1=True,
                   clear_l1=True, eps_cs=True, temp_mode="linear", joint_labels=True,
                   joint_feats=["R"], clear_deg=2, clear_shrink=[0.0, 0.9, 0.8],
                   site_trans=True, prior_scale=1.2)
V2_FULL = dict(alpha=1e-3, nwp_df=5, nwp_feats="R_rough_tamp", harm_k=1)

def eval_maker(maker):
    m = maker().fit(fit_df)
    p = [np.asarray(m.predict(None, h.copy(), f.copy()), dtype=float) for cid, h, f in cases]
    off = score(np.concatenate(p), truth)
    fs = []
    for mo, fitm, c, t in FOLDS:
        mm = maker().fit(fitm)
        pp = [np.asarray(mm.predict(None, h.copy(), f.copy()), dtype=float) for cid, h, f in c]
        fs.append(score(np.concatenate(pp), t))
    return off, float(np.mean(fs))

def eval_sol():
    m = sol.fit(fit_df)
    p = [sol.predict(m, h.copy(), f.copy()) for cid, h, f in cases]
    off = score(np.concatenate(p), truth)
    fs = []
    for mo, fitm, c, t in FOLDS:
        mm = sol.fit(fitm)
        pp = [sol.predict(mm, h.copy(), f.copy()) for cid, h, f in c]
        fs.append(score(np.concatenate(pp), t))
    return off, float(np.mean(fs))

def eval_blend(ws=0.9, wv=0.1):
    def one(fitx, cs):
        a = Q3Struct(**STRUCT_FULL).fit(fitx)
        b = Q3Model2(**V2_FULL).fit(fitx)
        ps = []
        for cid, h, f in cs:
            p1 = np.asarray(a.predict(None, h.copy(), f.copy()), dtype=float)
            p2 = np.asarray(b.predict(None, h.copy(), f.copy()), dtype=float)
            ps.append(ws * p1 + wv * p2)
        return ps
    off = score(np.concatenate(one(fit_df, cases)), truth)
    fs = []
    for mo, fitm, c, t in FOLDS:
        fs.append(score(np.concatenate(one(fitm, c)), t))
    return off, float(np.mean(fs))

rows = []
off, fs = eval_sol()
rows.append(("最终方案（纯结构分解模型，最终 solution.py）", off, fs))
print(rows[-1], flush=True)
rows.append(("早期集成（结构 0.90 + 状态岭回归 0.10）", *eval_blend(0.9, 0.1)))
print(rows[-1], flush=True)
for label, maker in [
    ("仅状态条件岭回归（岭回归 1.0）", lambda: Q3Model2(**V2_FULL)),
    ("NWP 特征加入 ε_q90（未简化版）", lambda: Q3Struct(**{**STRUCT_FULL, "nwp_feats": "R_rough_tamp_ramp_q90"})),
    ("去掉 NWP ramp 特征", lambda: Q3Struct(**{**STRUCT_FULL, "nwp_feats": "R_rough_tamp"})),
    ("去掉 NWP rough 特征", lambda: Q3Struct(**{**STRUCT_FULL, "nwp_feats": "R_tamp_ramp"})),
    ("去掉历史先验（仅用 NWP 后验）", lambda: Q3Struct(**{**STRUCT_FULL, "use_prior": False})),
    ("NWP 似然改为高斯（去掉 t 重尾）", lambda: Q3Struct(**{**STRUCT_FULL, "nwp_df": None})),
    ("NWP 似然 t 自由度改为 5", lambda: Q3Struct(**{**STRUCT_FULL, "nwp_df": 5})),
    ("去掉 clear 状态均值收缩", lambda: Q3Struct(**{**STRUCT_FULL, "clear_shrink": 1.0})),
    ("去掉 clear 二次项（改线性）", lambda: Q3Struct(**{**STRUCT_FULL, "clear_deg": 1})),
    ("去掉分站点转移矩阵（改合并）", lambda: Q3Struct(**{**STRUCT_FULL, "site_trans": False})),
    ("去掉先验温度校准（prior^1.2）", lambda: Q3Struct(**{**STRUCT_FULL, "prior_scale": 1.0})),
    ("去掉联合聚类中的 R 特征", lambda: Q3Struct(**{**STRUCT_FULL, "joint_labels": False})),
    ("温度偏差改用状态均值", lambda: Q3Struct(**{**STRUCT_FULL, "temp_mode": "state_mean"})),
    ("去掉 ε_nwp 的 cs 修正项", lambda: Q3Struct(**{**STRUCT_FULL, "eps_cs": False})),
    ("去掉 L1 中位数回归（改最小二乘）", lambda: Q3Struct(**{**STRUCT_FULL, "eps_l1": False, "clear_l1": False})),
]:
    off, fs = eval_maker(maker)
    rows.append((label, off, fs))
    print(f"{label:38s} official={off:.4f} folds={fs:.4f}", flush=True)

out = pd.DataFrame(rows, columns=["variant", "official", "folds_mean"])
out["delta_official"] = out.official - out.official.iloc[0]
OUT = Q3_DIR / "结果"
OUT.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT / "q3_ablations.csv", index=False)