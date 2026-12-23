# -*- coding: utf-8 -*-
"""Q3 local experiment harness: replicate run.py split + seasonal rolling folds."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"D:\5th semester\随机过程\final")
DATA = ROOT / "Wanxiang_PV_Student" / "train.csv"
CAP = {"A": 8.0, "B": 15.0, "C": 25.0}


def load_train():
    df = pd.read_csv(DATA, parse_dates=["time"])
    return df


def official_split(train):
    """Exactly mirrors run.py default validation."""
    cutoff = train.time.min() + pd.Timedelta(days=365 - 32)
    cases, labels = [], []
    tail = train[train.time >= cutoff]
    for site, d in tail.groupby("site"):
        d = d.sort_values("time")
        for i in range(4):
            c = d.iloc[i * 768:(i + 1) * 768]
            cases.append((f"{site}{i+1:02d}", c.iloc[:-96].reset_index(drop=True),
                          c.iloc[-96:, :5].reset_index(drop=True)))
            labels.append(c.iloc[-96:])
    truth = pd.concat(labels, ignore_index=True)
    return train[train.time < cutoff].copy(), cases, truth


def make_block_cases(df, eval_days, block_days=8):
    """Build cases from listed prediction days (last day of each block)."""
    cases, labels = [], []
    for site, d in df.groupby("site"):
        d = d.sort_values("time").reset_index(drop=True)
        times = d.time
        for k, day in enumerate(eval_days):
            day = pd.Timestamp(day)
            block_start = day - pd.Timedelta(days=block_days - 1)
            m = (times >= block_start) & (times < day + pd.Timedelta(days=1))
            c = d[m]
            if len(c) != block_days * 96:
                continue
            cid = f"{site}_{day.strftime('%m%d')}"
            cases.append((cid, c.iloc[:-96].reset_index(drop=True),
                          c.iloc[-96:, :5].reset_index(drop=True)))
            labels.append(c.iloc[-96:])
    truth = pd.concat(labels, ignore_index=True)
    return cases, truth


def score(pred_mw, truth):
    """pred_mw: (N,96) or flat array aligned with truth rows."""
    p = np.asarray(pred_mw, dtype=float).reshape(-1)
    y = truth["power_mw"].to_numpy()
    cap = truth["capacity_mw"].to_numpy()
    return float(np.mean(np.abs(p - y) / cap) * 100)


def naive_predict(cases):
    preds = []
    for cid, h, f in cases:
        preds.append(h["power_mw"].to_numpy()[-96:])
    return np.concatenate(preds)


def eval_model(fit_fn, predict_fn, train_df, cases, truth, label=""):
    model = fit_fn(train_df)
    preds = []
    for cid, h, f in cases:
        p = np.asarray(predict_fn(model, h, f), dtype=float)
        assert p.shape == (96,) and np.isfinite(p).all(), (cid, p.shape)
        preds.append(p)
    p = np.concatenate(preds)
    s = score(p, truth)
    if label:
        print(f"{label}: nMAE = {s:.4f}%")
    return p, s


if __name__ == "__main__":
    tr = load_train()
    fit_df, cases, truth = official_split(tr)
    print("fit rows:", len(fit_df), "cases:", [c[0] for c in cases])
    print("truth rows:", len(truth), "days:", truth.groupby("site").time.agg(["min", "max"]).to_dict())
    naive = naive_predict(cases)
    print("SeasonalNaive validation nMAE = %.4f%%" % score(naive, truth))

    # original solution
    def orig_fit(train):
        models = {}
        for site, df in train.groupby("site"):
            x = df.nwp_ghi.to_numpy() / 1000
            y = (df.power_mw / df.capacity_mw).to_numpy()
            models[site] = (x @ y) / (x @ x + 1.0)
        return models

    def orig_pred(models, h, f):
        coef = models[f.site.iloc[0]]
        return np.clip(coef * f.nwp_ghi.to_numpy() / 1000, 0, 1) * f.capacity_mw.to_numpy()

    eval_model(orig_fit, orig_pred, fit_df, cases, truth, "original solution")