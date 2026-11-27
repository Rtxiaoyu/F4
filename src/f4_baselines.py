"""F4 基线对照表（含赛题口径的完整迭代链条）"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f4_common as C
import f4_model as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tr = pd.read_parquet(os.path.join(ROOT, "work", "cache", "train.parquet"))
fit, val = C.split(tr, "2026-09-12", strict=True)
y = val.y.to_numpy(float); g = val.lgs_company_nm
print("cut=2026-09-12 strict=True  fit", len(fit), "val", len(val), "meanY", round(y.mean(), 2))

def rep(name, T):
    r = C.score_detail(g, y, T, verbose=False)
    print(f"{name:42s} meanT={T.mean():7.2f} ME={r['ME']:7.2f} "
          f"Pen_on={r['pen_ontime']:8.2f} Pen_sev={r['pen_severe']:8.2f} "
          f"B={r['B']:8.2f} A={r['A']:8.2f}")
    return r

print("\n--- B0 全局常数 ---")
for q in [.90, .95, .97, .98]:
    rep(f"B0 全局 q{q:.2f}", np.full(len(val), fit.y.quantile(q)))
for q in [.97, .98]:
    rep(f"B0 全局 q{q:.2f}-24", np.full(len(val), fit.y.quantile(q) - 24))

print("\n--- B1 按服务商常数 ---")
for q in [.90, .95, .97, .98]:
    m = fit.groupby("lgs_company_nm").y.quantile(q)
    rep(f"B1 服务商 q{q:.2f}", g.map(m).to_numpy(float))
for q in [.95, .97, .98]:
    m = fit.groupby("lgs_company_nm").y.quantile(q) - 24
    rep(f"B1 服务商 q{q:.2f}-24", g.map(m).to_numpy(float))

print("\n--- B2 服务商×渠道经验分位数（分层回退）---")
horizon = (C.cut_ts("2026-09-12") - fit.pay_ts.min()) / 3600.0
w = M.ipcw_weights(fit.y.to_numpy(float), horizon)
def group_q(keys, q, weighted=False):
    d = fit[keys].copy(); d["y"] = fit.y; d["w"] = w
    if weighted:
        out = {}
        for k, s in d.groupby(keys, observed=True):
            o = np.argsort(s.y.to_numpy()); vv = s.y.to_numpy()[o]; ww = s.w.to_numpy()[o]
            cw = np.cumsum(ww) - .5 * ww; cw /= cw[-1]
            out[k] = np.interp(q, cw, vv)
        ks = list(out.keys())
        if len(keys) > 1:
            idx = pd.MultiIndex.from_tuples(ks, names=keys)
        else:
            idx = pd.Index([k[0] if isinstance(k, tuple) else k for k in ks], name=keys[0])
        return pd.Series(list(out.values()), index=idx)
    return d.groupby(keys, observed=True).y.quantile(q)
for q in [.95, .97, .98]:
    for weighted in [False, True]:
        key = pd.MultiIndex.from_arrays([val.lgs_company_nm, val.shpp_chnl])
        hi = group_q(["lgs_company_nm", "shpp_chnl"], q, weighted)
        par = group_q(["lgs_company_nm"], q, weighted)
        n = fit.groupby(["lgs_company_nm", "shpp_chnl"], observed=True).size()
        qg = hi.reindex(key).to_numpy(float); qp = par.reindex(val.lgs_company_nm).to_numpy(float)
        ng = n.reindex(key).fillna(0).to_numpy(float); ww = ng / (ng + 3000)
        T = ww * np.nan_to_num(qg, nan=0) + (1 - ww) * qp
        rep(f"B2 lsp×chnl q{q:.2f}-24 ipcw={weighted}", T - 24)

print("\n--- B3 同上但按服务商分别微调常数偏移（oracle 上界参考）---")
# 仅作说明：用验证集真值找到每个服务商恰好达标的最小常数（不可用于提交）
for q in [.95, .97]:
    key = pd.MultiIndex.from_arrays([val.lgs_company_nm, val.shpp_chnl])
    hi = group_q(["lgs_company_nm", "shpp_chnl"], q); par = group_q(["lgs_company_nm"], q)
    n = fit.groupby(["lgs_company_nm", "shpp_chnl"], observed=True).size()
    qg = hi.reindex(key).to_numpy(float); qp = par.reindex(val.lgs_company_nm).to_numpy(float)
    ng = n.reindex(key).fillna(0).to_numpy(float); ww = ng / (ng + 3000)
    base = ww * np.nan_to_num(qg, nan=0) + (1 - ww) * qp - 24
    for delta in [0, 10, 20, 30, 40]:
        rep(f"B2 q{q:.2f}-24 +{delta}h (统一缓冲)", base + delta)

print("\n--- 链路四段耗时结构（用于方案文档）---")
seg = pd.DataFrame({"wh": fit.s_out - fit.lag_h, "fm": fit.s_dest - fit.s_out,
                    "cu": fit.s_release - fit.s_customs, "lm": fit.y - fit.s_dest})
print(seg.apply(lambda s: s[(s > 0) & (s < 800)].quantile([.1, .5, .9, .97])).round(1).to_string())
print("\n节点非空率:")
for c in ["s_pack", "s_out", "s_takeoff", "s_customs", "s_release", "s_dest", "s_accept", "s_outsend"]:
    print(" ", c, round(fit[c].notna().mean() * 100, 1), "%")
