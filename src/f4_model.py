"""F4 主建模管线：条件分布预测 + 分服务商约束优化。

目标分解：y = (issue-pay) + (sign-issue)。第一项 lag_h 在决策时点完全已知，
只对残差 r = sign-issue 建模，预测时把 lag_h 精确加回。
"""
import os
import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")

CAT_BASE = ["shpp_prvn_nm", "shpp_city_nm", "stk_cate_tp_nm", "shpp_chnl",
            "lgs_company_nm", "combine_flag", "combine_type", "start_airport_cd",
            "end_airport_cd", "mode_category", "business_tp", "operation_type",
            "route_cat", "sale_area", "send_country_nm"]

TAU = np.array([
    0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50,
    0.60, 0.70, 0.75, 0.80, 0.83, 0.85, 0.87, 0.88, 0.89, 0.90,
    0.91, 0.92, 0.93, 0.94, 0.95, 0.955, 0.96, 0.965, 0.97, 0.975,
    0.98, 0.985, 0.99, 0.992, 0.995, 0.997, 0.998, 0.999], dtype=np.float64)
K = len(TAU)
I990 = int(np.where(TAU == .99)[0][0])
I970 = int(np.where(TAU == .97)[0][0])
I050 = int(np.where(TAU == .05)[0][0])
I010 = int(np.where(TAU == .01)[0][0])


# ---------------------------------------------------------------- 特征工程
def make_features(df, hist=None, with_time=True, with_dayidx=False):
    d = pd.DataFrame(index=df.index)
    for c in CAT_BASE:
        d[c] = df[c].astype("category")
    d["pkg_goods_cnt"] = df.pkg_goods_cnt.astype("float32")
    d["log_weight"] = np.log1p(df.weight.clip(0, 1e7)).astype("float32")
    d["log_goods"] = np.log1p(df.pkg_goods_cnt).astype("float32")
    d["log_w_per_item"] = np.log1p(df.weight.clip(0, 1e7) / np.maximum(df.pkg_goods_cnt, 1)).astype("float32")
    d["lag_h"] = df.lag_h.astype("float32")
    d["log_lag"] = np.log1p(df.lag_h).astype("float32")
    if with_time:
        d["pay_dow"] = df.pay_dow.astype("float32")
        d["pay_hour"] = df.pay_hour.astype("float32")
        d["issue_dow"] = df.issue_dow.astype("float32")
        d["issue_hour"] = df.issue_hour.astype("float32")
    if with_dayidx:
        d["pay_dayidx"] = df.pay_dayidx.astype("float32")
        d["issue_dayidx"] = (df.issue_ts / 86400.0).astype("float32")
    d["lsp_chnl"] = (df.lgs_company_nm + "|" + df.shpp_chnl).astype("category")
    d["lsp_mode"] = (df.lgs_company_nm + "|" + df.mode_category).astype("category")
    d["lsp_prvn"] = (df.lgs_company_nm + "|" + df.shpp_prvn_nm).astype("category")
    d["route_key"] = (df.lgs_company_nm + "|" + df.mode_category + "|" +
                      df.start_airport_cd + "|" + df.end_airport_cd + "|" +
                      df.stk_cate_tp_nm + "|" + df.route_cat).astype("category")
    d["post_prefix"] = df.shpp_post_no.str.slice(3, 6).astype("category")
    if hist:
        arrays = {}
        for name, table, keys in hist:
            idx = (pd.MultiIndex.from_arrays([df[k] for k in keys])
                   if len(keys) > 1 else df[keys[0]])
            for col in table.columns:
                arrays[(name, col)] = table[col].reindex(idx).to_numpy("float32")
        # 分层回退：细粒度表缺失时逐层用粗粒度表补齐（只保留回退后的 7 个数值特征）
        for col in ["wh_p50", "fm_p50", "cu_p50", "lm_p50", "wh_p90", "lm_p90", "node_cov"]:
            vals = [v for (nm, c), v in arrays.items() if c == col]
            if not vals: continue
            out = np.full(len(df), np.nan, "float32")
            for v in vals:
                out = np.where(np.isnan(out), v, out)
            fill = np.nanmean(out) if np.isfinite(out).any() else 0.0
            d["hist_" + col] = np.nan_to_num(out, nan=fill)
    return d


def build_hist(fit):
    """由 43 环节时间戳聚合四段链路耗时（仅历史统计）。"""
    d = fit
    tmp = pd.DataFrame({
        "lgs_company_nm": d.lgs_company_nm, "shpp_chnl": d.shpp_chnl,
        "mode_category": d.mode_category, "stk_cate_tp_nm": d.stk_cate_tp_nm,
        "start_airport_cd": d.start_airport_cd, "end_airport_cd": d.end_airport_cd,
        "route_cat": d.route_cat})
    seg = {"wh": d.s_out - d.lag_h, "fm": d.s_dest - d.s_out,
           "cu": d.s_release - d.s_customs, "lm": d.y - d.s_dest}
    for k, v in seg.items():
        tmp[k] = v.where((v > 0) & (v < 800))
    tmp["ncov"] = d.s_dest.notna().astype("float32")
    specs = [
        ("h_lspchnl", ["lgs_company_nm", "shpp_chnl"]),
        ("h_lspmode", ["lgs_company_nm", "mode_category"]),
        ("h_route", ["lgs_company_nm", "mode_category", "stk_cate_tp_nm",
                     "start_airport_cd", "end_airport_cd", "route_cat"]),
        ("h_lsp", ["lgs_company_nm"]),
    ]
    out = []
    for name, keys in specs:
        g = tmp.groupby(keys, observed=True)
        tab = pd.DataFrame(index=g.size().index)
        for k in ["wh", "fm", "cu", "lm"]:
            tab[k + "_p50"] = g[k].median()
        tab["wh_p90"] = g["wh"].quantile(.9)
        tab["lm_p90"] = g["lm"].quantile(.9)
        tab["node_cov"] = g["ncov"].mean()
        out.append((name, tab.astype("float32"), keys))
    return out


# ---------------------------------------------------------------- 形状建模
def wquantile(v, w, taus):
    if len(v) == 0:
        return np.full(len(taus), np.nan)
    o = np.argsort(v)
    v, w = v[o], w[o]
    cw = np.cumsum(w) - 0.5 * w
    cw /= max(cw[-1], 1e-9)
    return np.interp(taus, cw, v)


def ipcw_weights(y, horizon_h, cap=5.0):
    w = 1.0 / np.clip(1.0 - y / max(horizon_h, 1.0), 0.20, 1.0)
    return np.clip(w, 1.0, cap)


def extrapolate(q):
    q = np.asarray(q, float).copy()
    b = max((q[I990] - q[I970]) / np.log(3.0), 2.0)
    m = TAU > .99
    q[m] = q[I990] + b * np.log(.01 / np.maximum(1.0 - TAU[m], 1e-6))
    bl = max((q[I050] - q[I010]) / np.log(5.0), 2.0)
    ml = TAU < .01
    q[ml] = q[I010] - bl * np.log(.01 / np.maximum(TAU[ml], 1e-4))
    return np.maximum.accumulate(q)


def build_shape(calib, e, w):
    df = pd.DataFrame({"e": np.asarray(e, "float32"), "w": np.asarray(w, "float32"),
                       "hi": calib.lgs_company_nm + "|" + calib.shpp_chnl,
                       "md": calib.lgs_company_nm + "|" + calib.mode_category,
                       "lo": calib.lgs_company_nm})
    def curves(col):
        return {k: extrapolate(wquantile(s.e.to_numpy(float), s.w.to_numpy(float), TAU))
                for k, s in df.groupby(col, observed=True, sort=False)}
    hi, md, lo = curves("hi"), curves("md"), curves("lo")
    glo = extrapolate(wquantile(df.e.to_numpy(float), df.w.to_numpy(float), TAU))
    return dict(hi=hi, md=md, lo=lo, glo=glo,
                cnt=df.groupby("hi", observed=True).size().to_dict())


def inflate(q, scale):
    """围绕中位数放大分布（不改变位置），用于冷启动/不确定性缓冲。
    scale 可为标量或与 q 同长的数组（逐行膨胀）。"""
    med = q[np.where(TAU == .5)[0][0]]
    if np.isscalar(scale):
        if scale == 1.0:
            return q
        return med + (q - med) * scale
    scale = np.asarray(scale, float)
    out = med + (q - med) * scale[:, None]
    return np.where(np.isclose(scale[:, None], 1.0), q, out)


def shape_for_rows(df, shape, shape_k=1500, cold_inflate=1.10, shape_scale=1.0,
                   lsp_scale_map=None):
    hi_keys = (df.lgs_company_nm + "|" + df.shpp_chnl).to_numpy()
    md_keys = (df.lgs_company_nm + "|" + df.mode_category).to_numpy()
    lo_keys = df.lgs_company_nm.to_numpy()
    keys = pd.DataFrame({"hi": hi_keys, "md": md_keys, "lo": lo_keys})
    Q = np.empty((len(df), K), "float32")
    hi, md, lo, glo, cnt = shape["hi"], shape["md"], shape["lo"], shape["glo"], shape["cnt"]
    lsp_scale = df.lgs_company_nm.map(lsp_scale_map).to_numpy(float) if lsp_scale_map else None
    for (hk, mk, lk), idx in keys.groupby(["hi", "md", "lo"], observed=True, sort=False).indices.items():
        idx = np.asarray(idx)
        parent = md.get(mk, lo.get(lk, glo))
        eff_scale = shape_scale * lsp_scale[idx] if lsp_scale is not None else shape_scale
        if hk in hi:
            n = cnt.get(hk, 0)
            a = n / (n + shape_k)
            q = a * hi[hk] + (1.0 - a) * parent
            q = inflate(q, eff_scale)
        else:  # 冷启动：新渠道，父层形状 + 方差膨胀
            q = inflate(parent, cold_inflate * eff_scale)
        Q[idx] = q.astype("float32")
    return Q


# ---------------------------------------------------------------- 约束优化
def _severe_prob(U):
    """给定候选 u=Q[:,j]，返回 1-F(u+24)（严重超时概率）。"""
    S = np.empty(U.shape, "float32")
    for i in range(0, len(U), 40000):
        q = U[i:i+40000]
        x = q + 24.0
        pos = np.clip((q[:, None, :] <= x[:, :, None]).sum(axis=2) - 1, 0, K - 2)
        q0 = np.take_along_axis(q, pos, axis=1)
        q1 = np.take_along_axis(q, np.minimum(pos + 1, K - 1), axis=1)
        t0 = TAU[pos]; t1 = TAU[np.minimum(pos + 1, K - 1)]
        frac = np.where(q1 > q0, (x - q0) / np.maximum(q1 - q0, 1e-6), 0.0)
        S[i:i+40000] = (1.0 - np.clip(t0 + frac * (t1 - t0), 0.0, 0.9999)).astype("float32")
    return S


def solve_provider(U, S, c_star, s_star, n_iter_inner=18, n_iter_outer=13):
    """min Σ(u) s.t. mean F(T)>=c*, mean(1-F(T+24))<=s*；拉格朗日乘子求解。"""
    n = len(U)
    rr = np.arange(n)
    tau32 = TAU.astype("float32")

    def inner(l2):
        sc = U + np.float32(l2) * S            # 外层固定 l2 时只算一次
        def pick(l1):
            j = np.argmin(sc - np.float32(l1) * tau32, axis=1)
            return j, float(tau32[j].mean()), float(S[rr, j].mean())
        j0, c0, s0 = pick(0.0)
        if c0 >= c_star:
            return j0, c0, s0
        lo, hi = 0.0, 1.0
        for _ in range(25):
            j, c, s = pick(hi)
            if c >= c_star: break
            hi *= 2.0
        for _ in range(n_iter_inner):
            mid = .5 * (lo + hi)
            j, c, s = pick(mid)
            if c < c_star: lo = mid
            else: hi = mid
        return pick(hi)

    j, cov, sev = inner(0.0)
    l2 = 0.0
    if sev > s_star:
        lo2, hi2 = 0.0, 1.0
        for _ in range(22):
            j, c, s = inner(hi2)
            if s <= s_star: break
            hi2 *= 2.0
        for _ in range(n_iter_outer):
            m2 = .5 * (lo2 + hi2)
            j, c, s = inner(m2)
            if s > s_star: lo2 = m2
            else: hi2 = m2
        l2 = hi2
        j, cov, sev = inner(l2)
    u = U[rr, j]
    return u, dict(cov=cov, sev=sev, l2=l2, mean_u=float(u.mean()))


def optimize_all(df, mu_total, Q, cfg, S=None):
    """mu_total = lag_h + mu_pred(x)；Q 为残差分位数曲线。"""
    if S is None:
        S = _severe_prob(Q)
    T = np.empty(len(df), "float64")
    info = {}
    groups = df.groupby("lgs_company_nm", observed=True, sort=False).indices
    for g, idx in groups.items():
        idx = np.asarray(idx)
        u, inf = solve_provider(Q[idx], S[idx], cfg["target_cov"], cfg["target_sev"])
        T[idx] = mu_total[idx] + u
        inf["n"] = len(idx)
        info[g] = inf
    lag = df.lag_h.to_numpy("float64")
    T = np.maximum(T, lag + 1.0)
    T = np.maximum(T, 1.0)
    return T, info
