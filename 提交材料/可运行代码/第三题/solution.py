"""次日光伏功率预测：联合聚类隐状态结构分解模型（纯 numpy/pandas）。

由数据生成机制诊断得到：lmd_ghi(t) ≈ cs_t · clear_day · ε_lmd(t)，
nwp_ghi(t) ≈ cs_t · R_day · ε_nwp(t)，且同一日 ε_lmd 与 ε_nwp 高度线性相关；
power_mw / capacity ≈ 三次多项式(lmd_ghi, lmd_temp) + 日级乘法噪声。

最终方法为单一隐状态结构分解模型：
  - 以日特征 [clear, rough, tamp, R] 拟合 3 成分 GMM 得到“阴/多云/晴”隐状态；
  - 历史 7 天用高斯观测似然做前向滤波，经分站点状态转移矩阵得到次日状态先验，
    并对先验做温度校准（prior^1.2）；
  - 次日 NWP 日特征 [R, nwp_rough, ntamp, nwp_ramp] 用 Student-t
    (df=2) 发射似然更新得状态后验；
  - 每个状态内用 L1 回归拟合 clear ~ R + R² 与 ε_lmd ~ ε_nwp（含太阳高度 cs 修正），
    并对阴/多云/晴状态的 clear 预测向状态均值收缩 (0.0/0.9/0.8) 以抑制
    NWP 日总量偏差的方差；用 tdiff ~ ntamp 修正状态内 NWP 温度偏差；
  - 对每个状态重建 lmd_hat(t) 代入已拟合的功率多项式 g，按状态后验加权。

仅依赖 numpy 与 pandas；不使用训练数据之外的任何信息。
"""
import numpy as np
import pandas as pd

_LAT = np.deg2rad(31.2)
_K = 3
_SEED = 1
_NWP_DF = 2.0
_PRIOR_SCALE = 1.2
_CLEAR_SHRINK = (0.0, 0.9, 0.8)


# ----------------------------------------------------------------------------
# 公共工具
# ----------------------------------------------------------------------------
def _solar_se(doy, hod, noon=12.0):
    dec = np.deg2rad(23.44) * np.sin(2 * np.pi * (np.asarray(doy, dtype=float) - 81) / 365.24)
    ha = np.deg2rad(15.0 * (np.asarray(hod, dtype=float) - noon))
    return np.clip(np.sin(_LAT) * np.sin(dec) + np.cos(_LAT) * np.cos(dec) * np.cos(ha), 0, None)


def _cs_of_times(times):
    t = pd.DatetimeIndex(times)
    doy = t.day_of_year.to_numpy()
    hod = t.hour.to_numpy() + t.minute.to_numpy() / 60.0
    return 1000.0 * _solar_se(doy, hod)


def _cs_sum(times):
    return float(np.sum(_cs_of_times(times)))


def _fourier(doy, k=1):
    t = np.asarray(doy, dtype=float) * (2 * np.pi / 365.0)
    cols = [np.ones_like(t)]
    for i in range(1, k + 1):
        cols += [np.cos(i * t), np.sin(i * t)]
    return np.column_stack(cols)


def _gauss_logpdf(x, mean, cov):
    inv = np.linalg.inv(cov)
    logdet = np.linalg.slogdet(cov)[1]
    xc = x - mean
    return -0.5 * (np.einsum("ij,jk,ik->i", xc, inv, xc) + logdet + len(mean) * np.log(2 * np.pi))


def _t_logpdf(x, mean, cov, df=5.0):
    inv = np.linalg.inv(cov)
    logdet = np.linalg.slogdet(cov)[1]
    xc = x - mean
    maha = np.einsum("ij,jk,ik->i", xc, inv, xc)
    return -0.5 * logdet - 0.5 * (df + len(mean)) * np.log1p(maha / df)


def _em_gmm(X, k=3, iters=200, seed=_SEED):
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
        nk = resp.sum(0) + 1e-8
        means = (resp.T @ X) / nk[:, None]
        covs = []
        for j in range(k):
            xc = X - means[j]
            covs.append((xc * resp[:, j:j + 1]).T @ xc / nk[j] + 1e-4 * np.eye(p))
        covs = np.array(covs)
        logp = np.zeros((n, k))
        for j in range(k):
            inv = np.linalg.inv(covs[j])
            logdet = np.linalg.slogdet(covs[j])[1]
            xc = X - means[j]
            logp[:, j] = -0.5 * (np.einsum("ij,jk,ik->i", xc, inv, xc) + logdet) + np.log(nk[j] / n)
        mx = logp.max(1, keepdims=True)
        resp = np.exp(logp - mx)
        resp /= resp.sum(1, keepdims=True)
    return resp.argmax(1), resp


def _fit_linear(X, y, l1=False, iters=25, ridge=1e-8):
    """最小二乘或 IRLS 中位数（L1）回归，X 需自带常数列。"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    beta = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ y)
    if not l1:
        return beta
    for _ in range(iters):
        r = y - X @ beta
        scale = max(np.median(np.abs(r)), 1e-6)
        w = 1.0 / np.maximum(np.abs(r), 0.05 * scale)
        beta = np.linalg.solve(X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1]), X.T @ (y * w))
    return beta


def _power_poly(lmd_ghi, lmd_temp):
    x = np.asarray(lmd_ghi, dtype=float) / 1000.0
    T = np.asarray(lmd_temp, dtype=float) / 10.0
    return np.column_stack([x, x ** 2, x ** 3, x * T, x * T ** 2, x ** 2 * T])


# ----------------------------------------------------------------------------
# A. 隐状态结构分解模型
# ----------------------------------------------------------------------------
class _StructModel:
    @staticmethod
    def _daily_table(df_site):
        d = df_site.sort_values("time").copy()
        d["date"] = d.time.dt.normalize()
        rows = []
        for date, g in d.groupby("date", sort=True):
            times = g["time"]
            cs = _cs_of_times(times)
            cs_sum = max(float(cs.sum()), 1.0)
            v = g.lmd_ghi.to_numpy()
            dv = v[v > 1.0]
            rough = np.mean(np.abs(np.diff(dv))) / max(np.mean(dv), 1e-6) if len(dv) > 10 else np.nan
            nv = g.nwp_ghi.to_numpy()
            ndv = nv[nv > 1.0]
            nrough = np.mean(np.abs(np.diff(ndv))) / max(np.mean(ndv), 1e-6) if len(ndv) > 10 else np.nan
            nramp = np.abs(np.diff(nv)).max() / max(nv.max(), 1e-6) if len(nv) > 1 else np.nan
            R = nv.sum() / cs_sum
            e = nv / np.maximum(cs * max(R, 1e-6), 1e-6)
            e = np.clip(e[cs > 30], 0, 4).ravel() if (cs > 30).sum() > 3 else np.array([1.0])
            rows.append((date, g.lmd_ghi.sum(), g.nwp_ghi.sum(), g.lmd_temp.mean(), g.nwp_temp.mean(),
                         rough, nrough, nramp, cs_sum, float(np.quantile(e, .9))))
        daily = pd.DataFrame(rows, columns=["date", "lmd_sum", "nwp_sum", "tmean", "ntmean",
                                             "rough", "nwp_rough", "nwp_ramp", "cs_sum", "eps_q90"])
        daily["doy"] = daily["date"].dt.day_of_year
        daily["clear"] = daily["lmd_sum"] / daily["cs_sum"]
        daily["R"] = daily["nwp_sum"] / daily["cs_sum"]
        B = _fourier(daily.doy.to_numpy(), 1)
        tc = np.linalg.lstsq(B, daily.tmean.to_numpy(), rcond=None)[0]
        daily["tamp"] = daily.tmean - B @ tc
        tcn = np.linalg.lstsq(B, daily.ntmean.to_numpy(), rcond=None)[0]
        daily["ntamp"] = daily.ntmean - B @ tcn
        return daily, tc, tcn

    def fit(self, train):
        train = train.copy()
        train["time"] = pd.to_datetime(train["time"])
        self.sites = sorted(train.site.unique())
        self.tc, self.tcn = {}, {}
        parts = []
        for s in self.sites:
            g = train[train.site == s].reset_index(drop=True)
            daily, tc, tcn = self._daily_table(g)
            daily["site"] = s
            parts.append(daily)
            self.tc[s], self.tcn[s] = tc, tcn
        dall = pd.concat(parts, ignore_index=True)
        self.daily = dall

        # ---- 隐状态：GMM 硬标签，使用观测特征与 NWP 日辐照特征 R 联合聚类 ----
        X = dall[["clear", "rough", "tamp", "R"]].to_numpy()
        med = np.nanmedian(X, axis=0)
        bad = ~np.isfinite(X)
        X[bad] = np.take(med, np.where(bad)[1])
        Z = (X - X.mean(0)) / (X.std(0) + 1e-8)
        lab, _ = _em_gmm(Z, k=_K, seed=_SEED)
        cm = dall.assign(lab=lab).groupby("lab")["clear"].mean().reindex(range(_K)).fillna(99).to_numpy()
        remap = {int(o): i for i, o in enumerate(np.argsort(cm))}
        dall["state"] = [remap[int(v)] for v in lab]

        # ---- 状态发射（历史日特征）与转移矩阵 ----
        self.emit = {}
        for k in range(_K):
            sub = dall.loc[dall.state == k, ["clear", "rough", "tamp"]].to_numpy()
            self.emit[k] = (sub.mean(0), np.cov(sub, rowvar=False) + 1e-4 * np.eye(3))
        T = np.ones((_K, _K)) * 0.5
        self.T_site = {}
        for s in self.sites:
            Ts = np.ones((_K, _K)) * 0.5
            seq = dall.loc[dall.site == s].sort_values("date")["state"].to_numpy()
            for a, b in zip(seq[:-1], seq[1:]):
                T[a, b] += 1
                Ts[a, b] += 1
            self.T_site[s] = Ts / Ts.sum(1, keepdims=True)
        self.T = T / T.sum(1, keepdims=True)

        # ---- NWP 日特征发射（Student-t 似然用） ----
        cols = ["R", "nwp_rough", "ntamp", "nwp_ramp"]
        self.nwp_emit = {}
        for k in range(_K):
            sub = dall.loc[dall.state == k, cols].to_numpy()
            self.nwp_emit[k] = (sub.mean(0), np.cov(sub, rowvar=False) + 1e-6 * np.eye(len(cols)))

        # ---- 状态内 clear ~ R 的 L1 回归 ----
        self.clear_coef = {}
        self.clear_mean_state = {}
        for k in range(_K):
            q = dall[dall.state == k]
            Xk = np.column_stack([np.ones(len(q)), q.R.to_numpy(), q.R.to_numpy() ** 2])
            self.clear_coef[k] = _fit_linear(Xk, q["clear"].to_numpy(), l1=True)
            self.clear_mean_state[k] = float(q["clear"].mean())

        # ---- 小时尺度 ε_lmd ~ ε_nwp（含太阳高度修正）的 L1 回归 ----
        hourly = []
        for s in self.sites:
            g = train[train.site == s].copy()
            g["date"] = g.time.dt.normalize()
            g["cs"] = _cs_of_times(g.time)
            dsub = dall[dall.site == s].set_index("date")
            g["state"] = g.date.map(dsub["state"])
            g["R"] = g.date.map(dsub["R"])
            g["clear"] = g.date.map(dsub["clear"])
            g["eps_nwp"] = g.nwp_ghi / (g.cs.clip(lower=1.0) * g.R.clip(lower=1e-6))
            g["eps_lmd"] = g.lmd_ghi / (g.cs.clip(lower=1.0) * g["clear"].clip(lower=1e-6))
            g["csn"] = g.cs / 1000.0
            hourly.append(g)
        hall = pd.concat(hourly, ignore_index=True)
        dh = hall[(hall.cs > 30) & (hall.R > 0.02) & (hall["clear"] > 0.02)].copy()
        dh["eps_nwp"] = dh.eps_nwp.clip(0.0, 3.0)
        dh = dh[np.isfinite(dh.eps_lmd)]
        self.eps_coef = {}
        for k in range(_K):
            q = dh[dh.state == k]
            en = q.eps_nwp.to_numpy()
            csn = q.csn.to_numpy()
            Xe = np.column_stack([np.ones(len(q)), en, csn, en * csn])
            self.eps_coef[k] = _fit_linear(Xe, q.eps_lmd.to_numpy(), l1=True)

        # ---- 日温度偏差 tdiff ~ ntamp（逐状态线性） ----
        td = (hall.assign(tdiff=hall.lmd_temp - hall.nwp_temp)
              .groupby(["site", "date", "state"], as_index=False)["tdiff"].mean())
        td2 = td.merge(dall[["site", "date", "state", "ntamp"]], on=["site", "date", "state"], how="left")
        self.temp_coef = {}
        for k in range(_K):
            q = td2[td2.state == k]
            Xt = np.column_stack([np.ones(len(q)), q.ntamp.to_numpy()])
            self.temp_coef[k] = np.linalg.lstsq(Xt, q.tdiff.to_numpy(), rcond=None)[0]

        # ---- 功率多项式 g（逐站点） ----
        self.g_coef = {}
        for s in self.sites:
            g = train[train.site == s]
            gg = g[g.lmd_ghi > 5]
            Xg = _power_poly(gg.lmd_ghi, gg.lmd_temp)
            yg = (gg.power_mw / gg.capacity_mw).to_numpy()
            self.g_coef[s] = np.linalg.lstsq(Xg.T @ Xg, Xg.T @ yg, rcond=None)[0]
        g = train[train.lmd_ghi > 5]
        Xg = _power_poly(g.lmd_ghi, g.lmd_temp)
        yg = (g.power_mw / g.capacity_mw).to_numpy()
        self.g_coef["all"] = np.linalg.lstsq(Xg.T @ Xg, Xg.T @ yg, rcond=None)[0]
        return self

    def _posterior(self, history, forecast, site):
        h = history.copy()
        f = forecast.copy()
        h["time"] = pd.to_datetime(h["time"])
        f["time"] = pd.to_datetime(f["time"])
        h["date"] = h["time"].dt.normalize()
        h = h.sort_values("time")
        Tm = self.T_site.get(site, self.T)
        alpha = None
        for date, g in h.groupby("date", sort=True):
            v = g.lmd_ghi.to_numpy()
            dv = v[v > 1.0]
            rough = np.mean(np.abs(np.diff(dv))) / max(np.mean(dv), 1e-6) if len(dv) > 10 else 0.12
            cs = max(float(_cs_of_times(g.time).sum()), 1.0)
            clear = v.sum() / cs
            doy = pd.Timestamp(date).day_of_year
            tamp = g.lmd_temp.mean() - float((_fourier(np.array([doy]), 1) @ self.tc[site])[0])
            feat = np.array([[clear, rough, tamp]])
            ll = np.array([_gauss_logpdf(feat, *self.emit[k])[0] for k in range(_K)])
            ll -= ll.max()
            lik = np.exp(ll)
            alpha = lik if alpha is None else (alpha @ Tm) * lik
            alpha = alpha / max(alpha.sum(), 1e-300)
        prior = (alpha @ Tm) if (alpha is not None) else np.ones(_K) / _K
        prior = np.maximum(prior, 1e-12) ** _PRIOR_SCALE
        prior = prior / prior.sum()

        fs = f.sort_values("time").reset_index(drop=True)
        cs = np.maximum(_cs_of_times(fs.time), 0.0)
        nv = fs.nwp_ghi.to_numpy()
        R = float(np.sum(nv)) / max(float(cs.sum()), 1.0)
        dvn = nv[nv > 1.0]
        nrough = np.mean(np.abs(np.diff(dvn))) / max(np.mean(dvn), 1e-6) if len(dvn) > 10 else 0.1
        nramp = np.abs(np.diff(nv)).max() / max(nv.max(), 1e-6) if len(nv) > 1 else 0.1
        doy = int(pd.Timestamp(fs.time.iloc[0]).day_of_year)
        ntamp = fs.nwp_temp.mean() - float((_fourier(np.array([doy]), 1) @ self.tcn[site])[0])
        e = nv / np.maximum(cs * max(R, 1e-6), 1e-6)
        e = np.clip(e[cs > 30], 0, 4).ravel() if (cs > 30).sum() > 3 else np.array([1.0])
        vals = {"R": R, "nwp_rough": nrough, "ntamp": ntamp, "nwp_ramp": nramp,
                "eps_q90": float(np.quantile(e, .9))}
        feat_n = np.array([[vals[c] for c in ["R", "nwp_rough", "ntamp", "nwp_ramp"]]])
        loglik = np.array([_t_logpdf(feat_n, *self.nwp_emit[k], df=_NWP_DF)[0] for k in range(_K)])
        logpost = np.log(np.maximum(prior, 1e-12)) + loglik
        logpost -= logpost.max()
        w = np.exp(logpost)
        w /= w.sum()
        return w, R, cs, fs, vals

    def predict(self, history, forecast):
        site = forecast["site"].iloc[0]
        if site not in self.tc:
            site = self.sites[0]
        w, R, cs, fs, vals = self._posterior(history, forecast, site)
        ghi = fs.nwp_ghi.to_numpy()
        temp = fs.nwp_temp.to_numpy()
        eps_nwp = np.where(cs > 30, ghi / (np.maximum(cs, 1.0) * max(R, 1e-6)), 1.0)
        eps_nwp = np.clip(eps_nwp, 0.0, 3.0)
        pn = np.zeros(len(fs))
        for k in range(_K):
            c_raw = float(self.clear_coef[k][0] + self.clear_coef[k][1] * R + self.clear_coef[k][2] * R * R)
            gamma = _CLEAR_SHRINK[k]
            c_hat = self.clear_mean_state[k] + gamma * (c_raw - self.clear_mean_state[k])
            c_hat = float(np.clip(c_hat, 0.01, 1.3))
            b = self.eps_coef[k]
            csn = cs / 1000.0
            eps_hat = b[0] + b[1] * eps_nwp + b[2] * csn + b[3] * eps_nwp * csn
            eps_hat = np.clip(eps_hat, 0.0, 2.5)
            lmd_hat = cs * c_hat * eps_hat
            tshift = float(self.temp_coef[k][0] + self.temp_coef[k][1] * vals["ntamp"])
            pn_k = _power_poly(lmd_hat, temp + tshift) @ self.g_coef.get(site, self.g_coef["all"])
            pn_k = np.clip(pn_k, 0.0, 1.0)
            pn_k[ghi <= 0] = 0.0
            pn += w[k] * pn_k
        return pn * fs.capacity_mw.to_numpy()


# ----------------------------------------------------------------------------
# 对外接口（与 run.py 一致）
# ----------------------------------------------------------------------------
class _EnsembleModel:
    """兼容现有接口的单模型包装：最终仅使用校准结构分解模型。"""
    def __init__(self):
        self.struct = _StructModel()

    def fit(self, train):
        self.struct.fit(train.copy())
        return self

    def predict(self, history, forecast):
        return self.struct.predict(history.copy(), forecast.copy())


def fit(train):
    """训练模型；train 为 pandas DataFrame（含 site/time/capacity_mw/nwp_/lmd_/power_mw）。"""
    return _EnsembleModel().fit(train)


def predict(model, history, forecast):
    """返回 forecast 对应的 96 点功率预测（MW）。"""
    pred = np.asarray(model.predict(history, forecast), dtype=float)
    return pred