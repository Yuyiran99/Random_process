# -*- coding: utf-8 -*-
"""Q3 pipeline v2: universal solar-geometry clearness R, 3-state HMM posterior,
state-conditional ridge models with R interactions. Pure numpy/pandas."""
from pathlib import Path
import numpy as np
import pandas as pd

LAT = np.deg2rad(31.2)


def _se(doy, hod, noon=12.0):
    dec = np.deg2rad(23.44) * np.sin(2 * np.pi * (np.asarray(doy, dtype=float) - 81) / 365.24)
    ha = np.deg2rad(15.0 * (np.asarray(hod, dtype=float) - noon))
    return np.clip(np.sin(LAT) * np.sin(dec) + np.cos(LAT) * np.cos(dec) * np.cos(ha), 0, None)


def _fourier_basis(doy, K=2):
    t = np.asarray(doy, dtype=float) * (2 * np.pi / 365.0)
    cols = [np.ones_like(t)]
    for k in range(1, K + 1):
        cols += [np.cos(k * t), np.sin(k * t)]
    return np.column_stack(cols)


def _cs_sum_for_day(times):
    t = pd.DatetimeIndex(times)
    doy = t.day_of_year.to_numpy()
    hod = t.hour.to_numpy() + t.minute.to_numpy() / 60.0
    return float(np.sum(1000.0 * _se(doy, hod)))


def _em_gmm(X, k=3, iters=200, seed=0):
    n, p = X.shape
    rng = np.random.default_rng(seed)
    centers = [X[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min([((X - c) ** 2).sum(1) for c in centers], axis=0)
        centers.append(X[rng.choice(n, p=d2 / d2.sum())])
    centers = np.array(centers)
    labels = np.argmin(((X[:, None, :] - centers[None]) ** 2).sum(2), axis=1)
    resp = np.eye(k)[labels]
    for _ in range(iters):
        Nk = resp.sum(0) + 1e-8
        means = (resp.T @ X) / Nk[:, None]
        covs = []
        for j in range(k):
            Xc = X - means[j]
            covs.append((Xc * resp[:, j:j + 1]).T @ Xc / Nk[j] + 1e-4 * np.eye(p))
        covs = np.array(covs)
        logp = np.zeros((n, k))
        for j in range(k):
            inv = np.linalg.inv(covs[j]); logdet = np.linalg.slogdet(covs[j])[1]
            Xc = X - means[j]
            logp[:, j] = -0.5 * (np.einsum("ij,jk,ik->i", Xc, inv, Xc) + logdet) + np.log(Nk[j] / n)
        mx = logp.max(1, keepdims=True)
        resp = np.exp(logp - mx); resp /= resp.sum(1, keepdims=True)
    return resp.argmax(1), means, covs, Nk / n, resp


def _t_logpdf(X, mean, cov, df=5.0):
    inv = np.linalg.inv(cov); logdet = np.linalg.slogdet(cov)[1]
    Xc = X - mean
    maha = np.einsum("ij,jk,ik->i", Xc, inv, Xc)
    return -0.5 * logdet - 0.5 * (df + len(mean)) * np.log1p(maha / df)


def _gauss_logpdf(X, mean, cov):
    inv = np.linalg.inv(cov); logdet = np.linalg.slogdet(cov)[1]
    Xc = X - mean
    return -0.5 * (np.einsum("ij,jk,ik->i", Xc, inv, Xc) + logdet + len(mean) * np.log(2 * np.pi))


class Q3Model2:
    def __init__(self, alpha=1e-3, feat_mode="B1", use_prior=True, nwp_feats="R_rough",
                 lik_scale=1.0, prior_scale=1.0, shrink=0.0, soft_fit=False, nwp_df=None, harm_k=2,
                 joint_feats=None):
        self.alpha = alpha
        self.feat_mode = feat_mode
        self.use_prior = use_prior
        self.nwp_feats = nwp_feats  # "R", "R_rough", "R_rough_tamp"
        self.lik_scale = lik_scale
        self.prior_scale = prior_scale
        self.shrink = shrink
        self.soft_fit = soft_fit
        self.nwp_df = nwp_df
        self.harm_k = harm_k
        self.joint_feats = joint_feats
        self.k = 3

    @staticmethod
    def _daily_table(df_site, harm_k=2):
        d = df_site.sort_values("time").copy()
        d["date"] = d.time.dt.normalize()
        rows = []
        for date, g in d.groupby("date", sort=True):
            v = g.lmd_ghi.to_numpy(); dv = v[v > 1.0]
            rough = np.mean(np.abs(np.diff(dv))) / max(np.mean(dv), 1e-6) if len(dv) > 10 else np.nan
            nv = g.nwp_ghi.to_numpy(); ndv = nv[nv > 1.0]
            nrough = np.mean(np.abs(np.diff(ndv))) / max(np.mean(ndv), 1e-6) if len(ndv) > 10 else np.nan
            nramp = np.abs(np.diff(nv)).max() / max(nv.max(), 1e-6) if len(nv) > 1 else np.nan
            cs = max(_cs_sum_for_day(g.sort_values("time").time), 1.0)
            # eps quantile using solar geometry
            times = g.sort_values("time").time
            t_idx = pd.DatetimeIndex(times)
            csv = 1000.0 * _se(t_idx.day_of_year.to_numpy(),
                               t_idx.hour.to_numpy() + t_idx.minute.to_numpy() / 60.0)
            Rv = nv.sum() / cs
            ev = nv / np.maximum(csv * max(Rv, 1e-6), 1e-6)
            ev = np.clip(ev[csv > 30], 0, 4).ravel() if (csv > 30).sum() > 3 else np.array([1.0])
            rows.append((date, g.lmd_ghi.sum(), g.nwp_ghi.sum(), g.lmd_temp.mean(), g.nwp_temp.mean(),
                         rough, nrough, nramp, float(np.quantile(ev, .9)), cs))
        daily = pd.DataFrame(rows, columns=["date", "lmd_sum", "nwp_sum", "tmean", "ntmean", "rough", "nwp_rough",
                                             "nwp_ramp", "eps_q90", "cs"])
        daily["doy"] = daily.date.dt.day_of_year
        daily["clear"] = daily.lmd_sum / daily.cs
        daily["R"] = daily.nwp_sum / daily.cs
        B2 = _fourier_basis(daily.doy.to_numpy(), harm_k)
        tc = np.linalg.lstsq(B2, daily.tmean.to_numpy(), rcond=None)[0]
        daily["tamp"] = daily.tmean - B2 @ tc
        tcn = np.linalg.lstsq(B2, daily.ntmean.to_numpy(), rcond=None)[0]
        daily["ntamp"] = daily.ntmean - B2 @ tcn
        return daily, tc, tcn

    def fit(self, train):
        train = train.copy()
        train["time"] = pd.to_datetime(train["time"])
        sites = sorted(train.site.unique())
        all_daily = []
        self.tc = {}; self.tcn = {}
        for s in sites:
            g = train[train.site == s].reset_index(drop=True)
            daily, tc, tcn = self._daily_table(g, harm_k=self.harm_k)
            daily["site"] = s
            all_daily.append(daily)
            self.tc[s] = tc; self.tcn[s] = tcn
        dall = pd.concat(all_daily, ignore_index=True)
        X = dall[["clear", "rough", "tamp"]].fillna(dall[["clear", "rough", "tamp"]].median())
        if self.joint_feats and "R" in self.joint_feats:
            X = pd.concat([X, dall[["R"]]], axis=1)
        X = X.to_numpy()
        self.cl_mean = X.mean(0); self.cl_std = X.std(0) + 1e-8
        Z = (X - self.cl_mean) / self.cl_std
        lab, gm_means, gm_covs, gm_w, gm_resp = _em_gmm(Z, k=self.k, seed=1)
        cm = dall.assign(lab=lab).groupby("lab")["clear"].mean()
        order = np.argsort(cm.reindex(range(self.k)).fillna(99).to_numpy())
        remap = {int(o): i for i, o in enumerate(order)}
        dall["state"] = [remap[int(v)] for v in lab]
        self.resp = np.zeros_like(gm_resp)
        for old, new in remap.items():
            self.resp[:, new] = gm_resp[:, old]
        self.dall_index = dall[["site", "date"]].copy()
        self.daily = dall
        self.emit = {}
        for k in range(self.k):
            sub = dall[dall.state == k][["clear", "rough", "tamp"]].to_numpy()
            self.emit[k] = (sub.mean(0), np.cov(sub, rowvar=False) + 1e-4 * np.eye(3))
        T = np.ones((self.k, self.k)) * 0.5
        for s in sites:
            seq = dall[dall.site == s].sort_values("date").state.to_numpy()
            for a, b in zip(seq[:-1], seq[1:]):
                T[a, b] += 1
        self.T = T / T.sum(1, keepdims=True)
        # NWP emission feature columns
        cols = ["R"]
        if "rough" in self.nwp_feats: cols.append("nwp_rough")
        if "tamp" in self.nwp_feats: cols.append("ntamp")
        if "ramp" in self.nwp_feats: cols.append("nwp_ramp")
        if "q90" in self.nwp_feats: cols.append("eps_q90")
        self._nwp_cols = cols
        self.nwp_emit = {}
        for k in range(self.k):
            sub = dall[dall.state == k][cols].to_numpy()
            self.nwp_emit[k] = (sub.mean(0), np.cov(sub, rowvar=False) + 1e-6 * np.eye(len(cols)))
        self.power = {}
        for s in sites:
            g = train[train.site == s].reset_index(drop=True)
            g["date"] = g.time.dt.normalize()
            smap = dall[dall.site == s].set_index("date")
            g["state"] = g.date.map(smap.state)
            g["R"] = g.date.map(smap.R)
            g["pn"] = g.power_mw / g.capacity_mw
            resp_s = self.resp[(dall.site == s).to_numpy()]
            date_to_resp = {d: resp_s[i] for i, d in enumerate(smap.index)}
            for k in range(self.k):
                if self.soft_fit:
                    sub = g[g.nwp_ghi > 0].copy()
                    wts = np.array([date_to_resp[d][k] for d in sub.date])
                    Xp = self._power_features(sub); yp = sub.pn.to_numpy()
                    WX = Xp * wts[:, None]
                    self.power[(s, k)] = np.linalg.solve(WX.T @ Xp + self.alpha * np.eye(Xp.shape[1]), WX.T @ yp)
                else:
                    sub = g[(g.state == k) & (g.nwp_ghi > 0)]
                    if len(sub) < 200:
                        sub = g[g.nwp_ghi > 0]
                    Xp = self._power_features(sub); yp = sub.pn.to_numpy()
                    self.power[(s, k)] = np.linalg.solve(Xp.T @ Xp + self.alpha * np.eye(Xp.shape[1]), Xp.T @ yp)
            sub = g[g.nwp_ghi > 0]
            Xp = self._power_features(sub); yp = sub.pn.to_numpy()
            self.power[(s, "all")] = np.linalg.solve(Xp.T @ Xp + self.alpha * np.eye(Xp.shape[1]), Xp.T @ yp)
        return self

    def _power_features(self, d, R=None):
        x = d["nwp_ghi"].to_numpy() / 1000.0
        T = d["nwp_temp"].to_numpy() / 10.0
        if R is None:
            R = d["R"].to_numpy() if "R" in d.columns else np.zeros(len(d))
        cols = [x, x**2, x**3, x*T, x*T**2, x**2*T]
        if self.feat_mode in ("B1", "B4"):
            cols += [x*R, x*R**2, R]
        if self.feat_mode == "B4":
            cols += [x*R**3, x*R*T]
        return np.column_stack(cols)

    def predict(self, models_unused, history, forecast, return_info=False):
        site = forecast["site"].iloc[0]
        h = history.copy(); f = forecast.copy()
        h["time"] = pd.to_datetime(h["time"]); f["time"] = pd.to_datetime(f["time"])
        h["date"] = h["time"].dt.normalize()
        alpha = None
        for date, g in h.groupby("date", sort=True):
            v = g.sort_values("time").lmd_ghi.to_numpy(); dv = v[v > 1.0]
            rough = np.mean(np.abs(np.diff(dv))) / max(np.mean(dv), 1e-6) if len(dv) > 10 else 0.12
            cs = max(_cs_sum_for_day(g.sort_values("time").time), 1.0)
            clear = v.sum() / cs
            doy = pd.Timestamp(date).day_of_year
            tmean = g.lmd_temp.mean()
            tamp = tmean - float((_fourier_basis(np.array([doy]), self.harm_k) @ self.tc[site])[0])
            feat = np.array([[clear, rough, tamp]])
            loglik = np.array([_gauss_logpdf(feat, *self.emit[k])[0] for k in range(self.k)])
            loglik -= loglik.max()
            lik = np.exp(loglik)
            alpha = lik if alpha is None else (alpha @ self.T) * lik
            alpha = alpha / max(alpha.sum(), 1e-300)
        prior = (alpha @ self.T) if (alpha is not None and self.use_prior) else np.ones(self.k) / self.k
        R = float(np.sum(f.nwp_ghi.to_numpy())) / max(_cs_sum_for_day(f.time), 1.0)
        fv = f.sort_values("time").nwp_ghi.to_numpy(); dvn = fv[fv > 1.0]
        nrough = np.mean(np.abs(np.diff(dvn))) / max(np.mean(dvn), 1e-6) if len(dvn) > 10 else 0.1
        doy = int(pd.Timestamp(f.time.iloc[0]).day_of_year)
        ntamp = f.nwp_temp.mean() - float((_fourier_basis(np.array([doy]), self.harm_k) @ self.tcn[site])[0])
        vals = {"R": R, "nwp_rough": nrough, "ntamp": ntamp}
        fvs = f.sort_values("time")
        nv_f = fvs.nwp_ghi.to_numpy()
        vals["nwp_ramp"] = float(np.abs(np.diff(nv_f)).max() / max(nv_f.max(), 1e-6)) if len(nv_f) > 1 else 0.1
        t_idx = pd.DatetimeIndex(fvs.time)
        cs_f = 1000.0 * _se(t_idx.day_of_year.to_numpy(),
                            t_idx.hour.to_numpy() + t_idx.minute.to_numpy() / 60.0)
        ef = nv_f / np.maximum(cs_f * max(R, 1e-6), 1e-6)
        ef = np.clip(ef[cs_f > 30], 0, 4).ravel() if (cs_f > 30).sum() > 3 else np.array([1.0])
        vals["eps_q90"] = float(np.quantile(ef, .9))
        feat_n = np.array([[vals[c] for c in self._nwp_cols]])
        if self.nwp_df is None:
            loglik = np.array([_gauss_logpdf(feat_n, *self.nwp_emit[k])[0] for k in range(self.k)])
        else:
            loglik = np.array([_t_logpdf(feat_n, *self.nwp_emit[k], df=self.nwp_df)[0] for k in range(self.k)])
        logpost = self.prior_scale * np.log(np.maximum(prior, 1e-12)) + self.lik_scale * loglik
        logpost -= logpost.max()
        w = np.exp(logpost); w /= w.sum()
        if return_info:
            return w, R, prior
        self.last_weights = w
        fs = f.sort_values("time").reset_index(drop=True)
        d = pd.DataFrame({"nwp_ghi": fs.nwp_ghi.to_numpy(), "nwp_temp": fs.nwp_temp.to_numpy()})
        Xp = self._power_features(d, R=np.full(len(d), R))
        pn = np.zeros(len(d))
        for k in range(self.k):
            pn += w[k] * np.clip(Xp @ self.power[(site, k)], 0, 1)
        if self.shrink > 0:
            pglob = np.clip(Xp @ self.power[(site, "all")], 0, 1)
            pn = (1 - self.shrink) * pn + self.shrink * pglob
        pn = np.clip(pn, 0, 1)
        pn[fs.nwp_ghi.to_numpy() <= 0] = 0
        return pn * fs.capacity_mw.to_numpy()