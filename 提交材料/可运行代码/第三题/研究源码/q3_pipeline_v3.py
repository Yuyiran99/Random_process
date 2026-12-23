# -*- coding: utf-8 -*-
"""Q3 structural model v3: HMM state posterior + explicit lmd-weather structure.

Generative findings (from EDA):
  lmd_ghi(t) ~= cs_t * clear_day * eps_lmd(t),  nwp_ghi(t) ~= cs_t * R_day * eps_nwp(t)
  * eps_lmd and eps_nwp are highly correlated within day (r = .64/.77/.98 by state)
  * clear_day | (R, state) is approximately linear in R with state-specific slope
  * power_mw / capacity ~= polynomial_3(lmd_ghi/1000, lmd_temp/10) + multiplicative day noise
So we predict E[lmd_ghi(t)] = cs_t * E[clear|R,state] * E[eps_lmd|eps_nwp(t),state],
then map through the learned deterministic power polynomial g.
"""
import numpy as np
import pandas as pd

LAT = np.deg2rad(31.2)
K = 3


def solar_se(doy, hod, noon=12.0):
    dec = np.deg2rad(23.44) * np.sin(2 * np.pi * (np.asarray(doy, float) - 81) / 365.24)
    ha = np.deg2rad(15.0 * (np.asarray(hod, float) - noon))
    return np.clip(np.sin(LAT) * np.sin(dec) + np.cos(LAT) * np.cos(dec) * np.cos(ha), 0, None)


def cs_of_times(times):
    t = pd.DatetimeIndex(times)
    doy = t.day_of_year.to_numpy()
    hod = t.hour.to_numpy() + t.minute.to_numpy() / 60.0
    return 1000.0 * solar_se(doy, hod)


def fourier_basis(doy, K_=2):
    t = np.asarray(doy, float) * (2 * np.pi / 365.0)
    cols = [np.ones_like(t)]
    for k in range(1, K_ + 1):
        cols += [np.cos(k * t), np.sin(k * t)]
    return np.column_stack(cols)


def em_gmm(X, k=3, iters=200, seed=1):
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
    return resp.argmax(1), resp


def em_hmm_gaussian(seqs, k=3, iters=60, seed=1):
    """Baum-Welch for a k-state Gaussian HMM on a list of feature sequences.
    Returns per-sequence gamma posteriors (list of arrays) and hard labels (concat)."""
    Zall = np.concatenate(seqs, axis=0)
    n, p = Zall.shape
    lab0, _ = em_gmm(Zall, k=k, seed=seed)
    labels = []
    means = np.zeros((k, p)); covs = np.zeros((k, p, p))
    rows = []
    pos = 0
    for s in seqs:
        Tn = len(s); labels.append(lab0[pos:pos + Tn]); rows.append((pos, pos + Tn)); pos += Tn
    lab_concat = np.concatenate(labels)
    for j in range(k):
        sub = Zall[lab_concat == j]
        if len(sub) < p + 1:
            sub = Zall[:max(p + 1, 10)]
        means[j] = sub.mean(0)
        covs[j] = np.cov(sub, rowvar=False) + 1e-4 * np.eye(p)
    pi = np.ones(k) / k
    T = np.ones((k, k)) * 0.5
    for s in labels:
        for a, b in zip(s[:-1], s[1:]):
            T[a, b] += 1
    T = T / T.sum(1, keepdims=True)
    invs = [np.linalg.inv(covs[j]) for j in range(k)]
    logdets = [np.linalg.slogdet(covs[j])[1] for j in range(k)]

    def log_emit(X):
        out = np.zeros((len(X), k))
        for j in range(k):
            Xc = X - means[j]
            out[:, j] = -0.5 * (np.einsum("ij,jk,ik->i", Xc, invs[j], Xc) + logdets[j] + p * np.log(2 * np.pi))
        return out

    gammas = None
    for it in range(iters):
        gammas = []
        pi_acc = np.zeros(k); T_acc = np.zeros((k, k))
        m_acc = np.zeros((k, p)); S_acc = np.zeros((k, p, p)); w_acc = np.zeros(k)
        for si, X in enumerate(seqs):
            Tn = len(X)
            logB = log_emit(X)
            # forward
            alpha = np.zeros((Tn, k)); c = np.zeros(Tn)
            a = pi * np.exp(logB[0] - logB[0].max())
            c[0] = a.sum() + 1e-300; alpha[0] = a / c[0]
            for t in range(1, Tn):
                a = (alpha[t - 1] @ T) * np.exp(logB[t] - logB[t].max())
                c[t] = a.sum() + 1e-300; alpha[t] = a / c[t]
            # backward
            beta = np.zeros((Tn, k)); beta[-1] = 1.0
            for t in range(Tn - 2, -1, -1):
                b = T @ (np.exp(logB[t + 1] - logB[t + 1].max()) * beta[t + 1])
                beta[t] = b / (c[t + 1] + 1e-300)
            gamma = alpha * beta
            gamma /= (gamma.sum(1, keepdims=True) + 1e-300)
            gammas.append(gamma)
            # accumulate
            pi_acc += gamma[0]
            w_acc += gamma.sum(0)
            m_acc += gamma.T @ X
            for j in range(k):
                Xc = X - means[j]
                S_acc[j] += (Xc * gamma[:, j:j + 1]).T @ Xc
            # xi
            for t in range(Tn - 1):
                Bn = np.exp(logB[t + 1] - logB[t + 1].max())
                xi = alpha[t][:, None] * T * (Bn * beta[t + 1])[None, :]
                xi /= (xi.sum() + 1e-300)
                T_acc += xi
        # M-step
        pi = pi_acc / pi_acc.sum()
        T = T_acc + 1e-3
        T = T / T.sum(1, keepdims=True)
        for j in range(k):
            Nj = w_acc[j] + 1e-8
            means[j] = m_acc[j] / Nj
            covs[j] = S_acc[j] / Nj + 1e-4 * np.eye(p)
            invs[j] = np.linalg.inv(covs[j]); logdets[j] = np.linalg.slogdet(covs[j])[1]
    hard = np.concatenate([np.argmax(g, axis=1) for g in gammas])
    return gammas, hard


def gauss_logpdf(x, mean, cov):
    inv = np.linalg.inv(cov); logdet = np.linalg.slogdet(cov)[1]
    xc = x - mean
    return -0.5 * (np.einsum("ij,jk,ik->i", xc, inv, xc) + logdet + len(mean) * np.log(2 * np.pi))


def t_logpdf(x, mean, cov, df=5.0):
    inv = np.linalg.inv(cov); logdet = np.linalg.slogdet(cov)[1]
    xc = x - mean
    maha = np.einsum("ij,jk,ik->i", xc, inv, xc)
    return -0.5 * logdet - 0.5 * (df + len(mean)) * np.log1p(maha / df)


def power_poly_features(lmd_ghi, lmd_temp):
    x = np.asarray(lmd_ghi, float) / 1000.0
    T = np.asarray(lmd_temp, float) / 10.0
    return np.column_stack([x, x**2, x**3, x * T, x * T**2, x**2 * T])


def _fit_linear(X, y, l1=False, iters=25, ridge=1e-8, w=None):
    """Least squares or IRLS L1 (median) regression; optional nonnegative weights w."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    if w is None:
        w = np.ones(len(y))
    else:
        w = np.asarray(w, float); w = w / max(w.mean(), 1e-12)
    sw = np.sqrt(w)
    Xs = X * sw[:, None]; ys = y * sw
    beta = np.linalg.solve(Xs.T @ Xs + ridge * np.eye(X.shape[1]), Xs.T @ ys)
    if not l1:
        return beta
    for _ in range(iters):
        r = y - X @ beta
        scale = max(np.median(np.abs(r)), 1e-6)
        wl = w / np.maximum(np.abs(r), 0.05 * scale)
        beta = np.linalg.solve(X.T @ (X * wl[:, None]) + ridge * np.eye(X.shape[1]), X.T @ (y * wl))
    return beta


class Q3Struct:
    """Structural predictor: state posterior + clear(R,state) + eps(eps_nwp,state) + g(lmd,T)."""

    def __init__(self, nwp_df=5.0, nwp_feats="R_rough", use_prior=True,
                 eps_deg=1, clear_deg=1, temp_mode="state_mean", lik_scale=1.0,
                 weight_mode="posterior", eps_clip=3.0, harm_k=2,
                 clear_feats="R", eps_l1=False, clear_l1=False, eps_cs=False, g_state=False, state_mode="gmm",
                 eps_weight_cs=False, clear_weight=False, joint_filter=False, joint_labels=False,
                 joint_feats=None, t_alpha=0.5, gmm_seed=1, eps_aux="", power_l1=False,
                 clear_shrink=1.0, eps_shrink=1.0, site_trans=False, prior_scale=1.0, **kw):
        self.nwp_df = nwp_df
        self.nwp_feats = nwp_feats
        self.use_prior = use_prior
        self.eps_deg = eps_deg
        self.clear_deg = clear_deg
        self.temp_mode = temp_mode
        self.lik_scale = lik_scale
        self.weight_mode = weight_mode
        self.eps_clip = eps_clip
        self.harm_k = harm_k
        if isinstance(clear_feats, dict):
            def _fl(v):
                return v.split("+") if isinstance(v, str) else list(v)
            self.clear_feats_map = {k: [c for c in _fl(v) if c not in ("R", "R2")] for k, v in clear_feats.items()}
            self.clear_feats = clear_feats.get(0, "R")
        else:
            fl = clear_feats.split("+") if isinstance(clear_feats, str) else list(clear_feats)
            self.clear_feats_map = {k: [c for c in fl if c not in ("R", "R2")] for k in range(K)}
            self.clear_feats = fl
        self.eps_l1 = eps_l1
        self.clear_l1 = clear_l1
        self.eps_cs = eps_cs
        self.g_state = g_state
        self.state_mode = state_mode
        self.eps_weight_cs = eps_weight_cs
        self.clear_weight = clear_weight
        self.joint_filter = joint_filter
        self.joint_labels = joint_labels
        self.joint_feats = joint_feats
        self.t_alpha = t_alpha
        self.gmm_seed = gmm_seed
        self.eps_aux = [c for c in eps_aux.split("+") if c] if isinstance(eps_aux, str) else list(eps_aux)
        self.power_l1 = power_l1
        self.clear_shrink = clear_shrink
        self.eps_shrink = float(eps_shrink)
        self.site_trans = site_trans
        self.prior_scale = float(prior_scale)
        if isinstance(clear_shrink, dict):
            self.clear_shrink_map = {k: float(v) for k, v in clear_shrink.items()}
        elif isinstance(clear_shrink, (list, tuple, np.ndarray)):
            self.clear_shrink_map = {k: float(clear_shrink[k]) for k in range(K)}
        else:
            self.clear_shrink_map = {k: float(clear_shrink) for k in range(K)}

    # ---------- daily feature table ----------
    @staticmethod
    def _daily_table(df_site, harm_k=2):
        d = df_site.sort_values("time").copy()
        d["date"] = d.time.dt.normalize()
        rows = []
        for date, g in d.groupby("date", sort=True):
            times = g["time"]
            cs = cs_of_times(times)
            cs_sum = max(float(cs.sum()), 1.0)
            v = g.lmd_ghi.to_numpy(); dv = v[v > 1.0]
            rough = np.mean(np.abs(np.diff(dv))) / max(np.mean(dv), 1e-6) if len(dv) > 10 else np.nan
            nv = g.nwp_ghi.to_numpy(); ndv = nv[nv > 1.0]
            nrough = np.mean(np.abs(np.diff(ndv))) / max(np.mean(ndv), 1e-6) if len(ndv) > 10 else np.nan
            nramp = np.abs(np.diff(nv)).max() / max(nv.max(), 1e-6) if len(nv) > 1 else np.nan
            R = nv.sum() / cs_sum
            e = nv / np.maximum(cs * max(R, 1e-6), 1e-6)
            e = np.clip(e[cs > 30], 0, 4).ravel() if (cs > 30).sum() > 3 else np.array([1.0])
            am = nv[(times.dt.hour + times.dt.minute / 60).to_numpy() < 12].sum() / max(nv.sum(), 1e-6)
            rows.append((date, g.lmd_ghi.sum(), g.nwp_ghi.sum(), g.lmd_temp.mean(), g.nwp_temp.mean(),
                         rough, nrough, nramp, cs_sum, float(np.quantile(e, .9)), float(e.std()), float(am)))
        daily = pd.DataFrame(rows, columns=["date", "lmd_sum", "nwp_sum", "tmean", "ntmean", "rough", "nwp_rough",
                                             "nwp_ramp", "cs_sum", "eps_q90", "eps_std", "nwp_am"])
        daily["doy"] = daily["date"].dt.day_of_year
        daily["clear"] = daily["lmd_sum"] / daily["cs_sum"]
        daily["R"] = daily["nwp_sum"] / daily["cs_sum"]
        B2 = fourier_basis(daily.doy.to_numpy(), harm_k)
        tc = np.linalg.lstsq(B2, daily.tmean.to_numpy(), rcond=None)[0]
        daily["tamp"] = daily.tmean - B2 @ tc
        tcn = np.linalg.lstsq(B2, daily.ntmean.to_numpy(), rcond=None)[0]
        daily["ntamp"] = daily.ntmean - B2 @ tcn
        daily["doy_sin"] = np.sin(2 * np.pi * daily.doy.to_numpy() / 365.0)
        daily["doy_cos"] = np.cos(2 * np.pi * daily.doy.to_numpy() / 365.0)
        daily["clear_p7"] = daily["clear"].shift(1).rolling(7, min_periods=1).mean()
        daily["R_p7"] = daily["R"].shift(1).rolling(7, min_periods=1).mean()
        daily["clear_last"] = daily["clear"].shift(1)
        return daily, tc, tcn

    def _nwp_cols_for(self):
        cols = ["R"]
        if "rough" in self.nwp_feats: cols.append("nwp_rough")
        if "tamp" in self.nwp_feats: cols.append("ntamp")
        if "ramp" in self.nwp_feats: cols.append("nwp_ramp")
        if "q90" in self.nwp_feats: cols.append("eps_q90")
        return cols

    def _clear_design(self, daily, k=0):
        cols = [np.ones(len(daily)), daily.R.to_numpy()]
        names = ["1", "R"]
        if self.clear_deg >= 2:
            cols.append(daily.R.to_numpy() ** 2); names.append("R2")
        for c in self.clear_feats_map.get(k, []):
            cols.append(daily[c].fillna(daily[c].median()).to_numpy()); names.append(c)
        return np.column_stack(cols), names

    @staticmethod
    def _eps_aux_columns(frame, clip=4.0):
        """Centered local-shape descriptors of hourly eps_nwp inside each day."""
        e = frame["eps_nwp"].clip(0.0, clip)
        ed = e.where(frame["cs"] > 30)
        keys = [frame["site"].to_numpy(), frame["date"].to_numpy()]
        gb = ed.groupby(keys)
        out = {}
        r3 = gb.transform(lambda s: s.rolling(3, center=True, min_periods=1).mean())
        r5 = gb.transform(lambda s: s.rolling(5, center=True, min_periods=1).mean())
        mx3 = gb.transform(lambda s: s.rolling(3, center=True, min_periods=1).max())
        mn3 = gb.transform(lambda s: s.rolling(3, center=True, min_periods=1).min())
        out["ma3"] = r3.fillna(e).to_numpy()
        out["ma5"] = r5.fillna(e).to_numpy()
        out["lag1"] = gb.shift(1).fillna(e).to_numpy()
        out["lead1"] = gb.shift(-1).fillna(e).to_numpy()
        out["max3"] = mx3.fillna(e).to_numpy()
        out["min3"] = mn3.fillna(e).to_numpy()
        out["range3"] = out["max3"] - out["min3"]
        return out

    def fit(self, train):
        train = train.copy()
        train["time"] = pd.to_datetime(train["time"])
        sites = sorted(train.site.unique())
        self.sites = sites
        self.tc, self.tcn = {}, {}
        parts = []
        for s in sites:
            g = train[train.site == s].reset_index(drop=True)
            daily, tc, tcn = self._daily_table(g, harm_k=self.harm_k)
            daily["site"] = s
            parts.append(daily)
            self.tc[s], self.tcn[s] = tc, tcn
        dall = pd.concat(parts, ignore_index=True)
        self.daily = dall

        cols = self._nwp_cols_for()
        self._nwp_cols = cols
        if self.joint_labels:
            jf = cols if self.joint_feats is None else [c for c in cols if c in self.joint_feats]
            X = dall[["clear", "rough", "tamp"] + jf].to_numpy()
        else:
            X = dall[["clear", "rough", "tamp"]].to_numpy()
        med = np.nanmedian(X, axis=0)
        bad = ~np.isfinite(X)
        X[bad] = np.take(med, np.where(bad)[1])
        mu, sd = X.mean(0), X.std(0) + 1e-8
        Z = (X - mu) / sd
        if self.state_mode == "hmm":
            seqs = []; pos = 0
            for p_ in parts:
                seqs.append(Z[pos:pos + len(p_)]); pos += len(p_)
            gammas, lab = em_hmm_gaussian(seqs, k=K, seed=self.gmm_seed)
        else:
            lab, resp = em_gmm(Z, k=K, seed=self.gmm_seed)
        cm = dall.assign(lab=lab).groupby("lab")["clear"].mean().reindex(range(K)).fillna(99).to_numpy()
        remap = {int(o): i for i, o in enumerate(np.argsort(cm))}
        dall["state"] = [remap[int(v)] for v in lab]

        # state emissions (history filter) - Gaussian on [clear, rough, tamp]
        self.emit = {}
        for k in range(K):
            sub = dall.loc[dall.state == k, ["clear", "rough", "tamp"]].to_numpy()
            self.emit[k] = (sub.mean(0), np.cov(sub, rowvar=False) + 1e-4 * np.eye(3))
        if self.joint_filter:
            self.emit_joint = {}
            for k in range(K):
                sub = dall.loc[dall.state == k, ["clear", "rough", "tamp"] + cols].to_numpy()
                self.emit_joint[k] = (sub.mean(0), np.cov(sub, rowvar=False) + 1e-4 * np.eye(3 + len(cols)))

        # transition
        T = np.ones((K, K)) * self.t_alpha
        self.T_site = {}
        for s in sites:
            Ts = np.ones((K, K)) * self.t_alpha
            seq = dall.loc[dall.site == s].sort_values("date")["state"].to_numpy()
            for a, b in zip(seq[:-1], seq[1:]):
                T[a, b] += 1; Ts[a, b] += 1
            self.T_site[s] = Ts / Ts.sum(1, keepdims=True)
        # pooled transition over all sites
        T = np.ones((K, K)) * self.t_alpha
        for s in sites:
            seq = dall.loc[dall.site == s].sort_values("date")["state"].to_numpy()
            for a, b in zip(seq[:-1], seq[1:]):
                T[a, b] += 1
        self.T = T / T.sum(1, keepdims=True)

        # NWP emission
        cols = self._nwp_cols_for()
        self._nwp_cols = cols
        self.nwp_emit = {}
        for k in range(K):
            sub = dall.loc[dall.state == k, cols].to_numpy()
            self.nwp_emit[k] = (sub.mean(0), np.cov(sub, rowvar=False) + 1e-6 * np.eye(len(cols)))

        # ---- structural regressions ----
        self.clear_names = {}
        self.clear_coef = {}
        self.clear_mean_state = {}
        for k in range(K):
            q = dall[dall.state == k]
            Xk, cnames = self._clear_design(q, k)
            self.clear_names[k] = cnames
            self.clear_coef[k] = _fit_linear(Xk, q["clear"].to_numpy(), l1=self.clear_l1,
                                             w=(q["cs_sum"].to_numpy() if self.clear_weight else None))
            self.clear_mean_state[k] = float(q["clear"].mean())

        # hourly frame for eps regressions
        hourly = []
        for s in sites:
            g = train[train.site == s].copy()
            g["date"] = g.time.dt.normalize()
            g["cs"] = cs_of_times(g.time)
            dsub = dall[dall.site == s].set_index("date")
            g["state"] = g.date.map(dsub["state"])
            g["R"] = g.date.map(dsub["R"])
            g["clear"] = g.date.map(dsub["clear"])
            g["eps_nwp"] = g.nwp_ghi / (g.cs.clip(lower=1.0) * g.R.clip(lower=1e-6))
            g["eps_lmd"] = g.lmd_ghi / (g.cs.clip(lower=1.0) * g["clear"].clip(lower=1e-6))
            g["csn"] = g.cs / 1000.0
            hourly.append(g)
        hall = pd.concat(hourly, ignore_index=True)
        hall = hall.sort_values(["site", "time"]).reset_index(drop=True)
        hall["eps_nwp"] = hall.eps_nwp.clip(0.0, self.eps_clip)
        if self.eps_aux:
            aux = self._eps_aux_columns(hall, clip=self.eps_clip)
            for name, arr in aux.items():
                hall["eps_" + name] = arr
        dh = hall[(hall.cs > 30) & (hall.R > 0.02) & (hall["clear"] > 0.02)].copy()
        dh = dh[np.isfinite(dh.eps_lmd)]
        self.eps_coef = {}
        self.eps_names = {}
        self.eps_median = {}
        for k in range(K):
            q = dh[dh.state == k]
            self.eps_median[k] = float(np.median(q.eps_lmd.to_numpy()))
            cols_e = [np.ones(len(q))] + [q.eps_nwp.to_numpy() ** d for d in range(1, self.eps_deg + 1)]
            enames = ["1"] + [f"e{d}" for d in range(1, self.eps_deg + 1)]
            for name in self.eps_aux:
                cols_e.append(q["eps_" + name].to_numpy()); enames.append(name)
            if self.eps_cs:
                cols_e += [q.csn.to_numpy(), q.eps_nwp.to_numpy() * q.csn.to_numpy()]
                enames += ["csn", "e_csn"]
            self.eps_names[k] = enames
            self.eps_coef[k] = _fit_linear(np.column_stack(cols_e), q.eps_lmd.to_numpy(), l1=self.eps_l1,
                                           w=(q.cs.to_numpy() if self.eps_weight_cs else None))
        # temperature bias per state (lmd_temp - nwp_temp daily mean)
        td = hall.assign(tdiff=hall.lmd_temp - hall.nwp_temp).groupby(["site", "date", "state"], as_index=False)["tdiff"].mean()
        self.tdiff_mean = {k: float(td.loc[td.state == k, "tdiff"].mean()) for k in range(K)}
        self.tdiff_var = float((hall.lmd_temp - hall.nwp_temp).var())
        # optional conditional temperature-bias regression per state (tdiff ~ ntamp[+R])
        self.temp_coef = {}
        if self.temp_mode in ("linear", "linear2"):
            td2 = td.merge(dall[["site", "date", "state", "ntamp", "R"]], on=["site", "date", "state"], how="left")
            for k in range(K):
                q = td2[td2.state == k]
                cols_t = [np.ones(len(q)), q.ntamp.to_numpy()]
                if self.temp_mode == "linear2":
                    cols_t.append(q.R.to_numpy())
                self.temp_coef[k] = np.linalg.lstsq(np.column_stack(cols_t), q.tdiff.to_numpy(), rcond=None)[0]

        # power polynomial g per site (or pooled)
        self.g_coef = {}
        for s in sites:
            g = train[train.site == s]
            gg = g[g.lmd_ghi > 5]
            Xg = power_poly_features(gg.lmd_ghi, gg.lmd_temp)
            yg = (gg.power_mw / gg.capacity_mw).to_numpy()
            self.g_coef[s] = _fit_linear(Xg, yg, l1=self.power_l1)
        g = train[train.lmd_ghi > 5]
        Xg = power_poly_features(g.lmd_ghi, g.lmd_temp)
        yg = (g.power_mw / g.capacity_mw).to_numpy()
        self.g_coef["all"] = _fit_linear(Xg, yg, l1=self.power_l1)
        if self.g_state:
            for s in sites:
                gs = train[train.site == s].copy()
                gs["date"] = gs.time.dt.normalize()
                gs["state"] = gs.date.map(dall[dall.site == s].set_index("date")["state"])
                for k in range(K):
                    gg = gs[(gs.state == k) & (gs.lmd_ghi > 5)]
                    if len(gg) < 600:
                        self.g_coef[(s, k)] = self.g_coef[s]
                    else:
                        Xg = power_poly_features(gg.lmd_ghi, gg.lmd_temp)
                        yg = (gg.power_mw / gg.capacity_mw).to_numpy()
                        self.g_coef[(s, k)] = np.linalg.lstsq(Xg.T @ Xg, Xg.T @ yg, rcond=None)[0]
        return self

    def _posterior(self, history, forecast, site):
        h = history.copy(); f = forecast.copy()
        h["time"] = pd.to_datetime(h["time"]); f["time"] = pd.to_datetime(f["time"])
        h["date"] = h["time"].dt.normalize()
        h = h.sort_values("time")
        Tm = self.T_site.get(site, self.T) if (self.site_trans and hasattr(self, "T_site")) else self.T
        alpha = None
        h_clear, h_R = [], []
        for date, g in h.groupby("date", sort=True):
            v = g.lmd_ghi.to_numpy()
            dv = v[v > 1.0]
            rough = np.mean(np.abs(np.diff(dv))) / max(np.mean(dv), 1e-6) if len(dv) > 10 else 0.12
            cs = max(float(cs_of_times(g.time).sum()), 1.0)
            clear = v.sum() / cs
            h_clear.append(clear)
            h_R.append(float(g.nwp_ghi.sum()) / cs)
            doy = pd.Timestamp(date).day_of_year
            tamp = g.lmd_temp.mean() - float((fourier_basis(np.array([doy]), self.harm_k) @ self.tc[site])[0])
            feat = np.array([[clear, rough, tamp]])
            if self.joint_filter:
                cs_v = np.maximum(cs_of_times(g.time), 0.0)
                nv_g = g.nwp_ghi.to_numpy()
                Rg = float(np.sum(nv_g)) / max(float(cs_v.sum()), 1.0)
                dvn_g = nv_g[nv_g > 1.0]
                nrough_g = np.mean(np.abs(np.diff(dvn_g))) / max(np.mean(dvn_g), 1e-6) if len(dvn_g) > 10 else 0.1
                nramp_g = np.abs(np.diff(nv_g)).max() / max(nv_g.max(), 1e-6) if len(nv_g) > 1 else 0.1
                ntamp_g = g.nwp_temp.mean() - float((fourier_basis(np.array([doy]), self.harm_k) @ self.tcn[site])[0])
                eg = nv_g / np.maximum(cs_v * max(Rg, 1e-6), 1e-6)
                eg = np.clip(eg[cs_v > 30], 0, 4).ravel() if (cs_v > 30).sum() > 3 else np.array([1.0])
                vh = {"R": Rg, "nwp_rough": nrough_g, "ntamp": ntamp_g, "nwp_ramp": nramp_g,
                      "eps_q90": float(np.quantile(eg, .9))}
                feat_j = np.array([[clear, rough, tamp] + [vh[c] for c in self._nwp_cols]])
                ll = np.array([gauss_logpdf(feat_j, *self.emit_joint[k])[0] for k in range(K)])
            else:
                ll = np.array([gauss_logpdf(feat, *self.emit[k])[0] for k in range(K)])
            ll -= ll.max()
            lik = np.exp(ll)
            alpha = lik if alpha is None else (alpha @ Tm) * lik
            alpha = alpha / max(alpha.sum(), 1e-300)
        prior = (alpha @ Tm) if (alpha is not None and self.use_prior) else np.ones(K) / K
        if self.prior_scale != 1.0:
            prior = np.maximum(prior, 1e-12) ** self.prior_scale
            prior = prior / prior.sum()
        fs = f.sort_values("time").reset_index(drop=True)
        cs = np.maximum(cs_of_times(fs.time), 0.0)
        nv = fs.nwp_ghi.to_numpy()
        R = float(np.sum(nv)) / max(float(cs.sum()), 1.0)
        dvn = nv[nv > 1.0]
        nrough = np.mean(np.abs(np.diff(dvn))) / max(np.mean(dvn), 1e-6) if len(dvn) > 10 else 0.1
        nramp = np.abs(np.diff(nv)).max() / max(nv.max(), 1e-6) if len(nv) > 1 else 0.1
        doy = int(pd.Timestamp(fs.time.iloc[0]).day_of_year)
        ntamp = fs.nwp_temp.mean() - float((fourier_basis(np.array([doy]), self.harm_k) @ self.tcn[site])[0])
        e = nv / np.maximum(cs * max(R, 1e-6), 1e-6)
        e = np.clip(e[cs > 30], 0, 4).ravel() if (cs > 30).sum() > 3 else np.array([1.0])
        vals = {"R": R, "nwp_rough": nrough, "ntamp": ntamp, "nwp_ramp": nramp,
                "eps_q90": float(np.quantile(e, .9)), "eps_std": float(e.std()),
                "nwp_am": float(nv[(fs.time.dt.hour + fs.time.dt.minute / 60).to_numpy() < 12].sum() / max(nv.sum(), 1e-6)),
                "doy_sin": float(np.sin(2 * np.pi * doy / 365.0)), "doy_cos": float(np.cos(2 * np.pi * doy / 365.0)),
                "clear_p7": float(np.mean(h_clear)) if h_clear else np.nan,
                "R_p7": float(np.mean(h_R)) if h_R else np.nan,
                "clear_last": float(h_clear[-1]) if h_clear else np.nan}
        feat_n = np.array([[vals[c] for c in self._nwp_cols]])
        if self.nwp_df is None:
            loglik = np.array([gauss_logpdf(feat_n, *self.nwp_emit[k])[0] for k in range(K)])
        else:
            loglik = np.array([t_logpdf(feat_n, *self.nwp_emit[k], df=self.nwp_df)[0] for k in range(K)])
        logpost = np.log(np.maximum(prior, 1e-12)) + self.lik_scale * loglik
        logpost -= logpost.max()
        w = np.exp(logpost); w /= w.sum()
        if self.weight_mode == "hard":
            w = np.zeros(K); w[int(np.argmax(w))] = 1.0
        return w, prior, R, cs, fs, vals

    def predict(self, models_unused, history, forecast, return_info=False):
        site = forecast["site"].iloc[0]
        if site not in self.tc:
            site = self.sites[0]
        w, prior, R, cs, fs, vals = self._posterior(history, forecast, site)
        if return_info:
            return w, prior, R
        ghi = fs.nwp_ghi.to_numpy()
        temp = fs.nwp_temp.to_numpy()
        eps_nwp = np.where(cs > 30, ghi / (np.maximum(cs, 1.0) * max(R, 1e-6)), 1.0)
        eps_nwp = np.clip(eps_nwp, 0.0, self.eps_clip)
        aux_pred = {}
        if self.eps_aux:
            tmp = pd.DataFrame({"site": fs.site.to_numpy(),
                                "date": pd.to_datetime(fs.time).dt.normalize().to_numpy(),
                                "cs": cs, "eps_nwp": eps_nwp})
            aux_pred = self._eps_aux_columns(tmp, clip=self.eps_clip)
        pn = np.zeros(len(fs))
        pks = []
        for k in range(K):
            cvec = []
            for name in self.clear_names[k]:
                if name == "1": cvec.append(1.0)
                elif name == "R": cvec.append(R)
                elif name == "R2": cvec.append(R * R)
                else: cvec.append(vals[name])
            c_raw = float(np.array(cvec) @ self.clear_coef[k])
            gamma = self.clear_shrink_map.get(k, 1.0)
            c_hat = self.clear_mean_state[k] + gamma * (c_raw - self.clear_mean_state[k])
            c_hat = float(np.clip(c_hat, 0.01, 1.3))
            edict = {"1": np.ones(len(fs)), "e1": eps_nwp, "csn": cs / 1000.0,
                     "e_csn": eps_nwp * cs / 1000.0}
            for d in range(2, self.eps_deg + 1):
                edict[f"e{d}"] = eps_nwp ** d
            for name, arr in aux_pred.items():
                edict[name] = arr
            eps_hat = np.zeros(len(fs))
            for j, nm in enumerate(self.eps_names[k]):
                eps_hat = eps_hat + self.eps_coef[k][j] * edict[nm]
            eps_hat = self.eps_median[k] + self.eps_shrink * (eps_hat - self.eps_median[k])
            eps_hat = np.clip(eps_hat, 0.0, 2.5)
            lmd_hat = cs * c_hat * eps_hat
            if self.temp_mode == "state_mean":
                tshift = self.tdiff_mean[k]
            elif self.temp_mode == "linear":
                tshift = float(self.temp_coef[k][0] + self.temp_coef[k][1] * vals["ntamp"])
            elif self.temp_mode == "linear2":
                tshift = float(self.temp_coef[k][0] + self.temp_coef[k][1] * vals["ntamp"] + self.temp_coef[k][2] * R)
            else:
                tshift = 0.0
            T_hat = temp + tshift
            pn_k = power_poly_features(lmd_hat, T_hat) @ self.g_coef.get((site, k) if self.g_state else site, self.g_coef.get(site, self.g_coef["all"]))
            pn_k = np.clip(pn_k, 0.0, 1.0)
            pn_k[ghi <= 0] = 0.0
            pks.append(pn_k)
            pn += w[k] * pn_k
        pks = np.array(pks)
        if self.weight_mode == "wmedian":
            order = np.argsort(pks, axis=0)
            ps = np.take_along_axis(pks, order, axis=0)
            cw = np.cumsum(w[order], axis=0)
            idx = np.argmax(cw >= 0.5, axis=0)
            pn = ps[idx, np.arange(pks.shape[1])]
        elif self.weight_mode == "mixmedian":
            floor = 1e-4
            m = np.maximum(pks, floor)
            sig = 0.035
            lo = np.full(pks.shape[1], 0.0)
            hi = np.maximum(pks.max(0) * 1.5, 0.05)
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                from math import erf
                z = (np.log(np.maximum(mid[None, :], 1e-6) / m)) / sig
                # normal cdf via erf approximation
                F = 0.5 * (1.0 + np.vectorize(erf)(z / np.sqrt(2.0)))
                Fm = (w[:, None] * F).sum(0)
                lo = np.where(Fm < 0.5, mid, lo)
                hi = np.where(Fm < 0.5, hi, mid)
            pn = 0.5 * (lo + hi)
            pn[ghi <= 0] = 0.0
        return pn * fs.capacity_mw.to_numpy()