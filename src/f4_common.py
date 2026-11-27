"""F4 验证框架与评分工具。

口径严格遵循赛题第 6 节：
- 训练侧：pay_time < 切分时刻 C 且 sign_time < C（当时已知的标签）
- 验证侧：pay_time ∈ [C, C+9d)，真值使用完整标签（含 C 之后才签收的慢件）
另提供 full-info 训练侧（pay<C，全部标签），用于逼近"最终模型可用全部训练数据"的情形。
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
DAY = 86400


def cut_ts(date_str):
    return int((pd.Timestamp(date_str) - pd.Timestamp("2026-01-01")).total_seconds())


def split(tr, cut="2026-09-12", span_days=9, strict=True):
    C = cut_ts(cut)
    m_val = (tr.pay_ts >= C) & (tr.pay_ts < C + span_days * DAY)
    m_fit = tr.pay_ts < C
    if strict:
        m_fit &= tr.sign_ts < C
    return tr.loc[m_fit].copy(), tr.loc[m_val].copy()


def score_detail(g, y, T, verbose=True):
    d = pd.DataFrame({"g": np.asarray(g), "y": np.asarray(y, float), "T": np.asarray(T, float)})
    me = abs(d["T"].mean() - d["y"].mean())
    r = (d["y"] <= d["T"]).groupby(d["g"]).mean()
    s = ((d["y"] - d["T"]) > 24).groupby(d["g"]).mean()
    pen_on = 5 * np.maximum(0, (0.90 - r) * 100).sum()
    pen_sev = 5 * np.maximum(0, (s - 0.03) * 100).sum()
    res = dict(ME=me, pen_ontime=pen_on, pen_severe=pen_sev,
               B=me + pen_on, A=me + pen_on + pen_sev, meanT=d["T"].mean(), meanY=d["y"].mean())
    if verbose:
        print("  " + "  ".join(f"{k}={v:.3f}" for k, v in res.items()))
        print("  准时率/严重超时 by LSP:")
        tab = pd.DataFrame({"n": d.groupby("g").size(), "ontime": r.round(4), "severe": s.round(4)})
        print("  " + tab.to_string().replace("\n", "\n  "))
    return res


if __name__ == "__main__":
    tr = pd.read_parquet(os.path.join(CACHE, "train.parquet"))
    for cut in ["2026-09-03", "2026-09-12"]:
        for strict in [True, False]:
            fit, val = split(tr, cut, strict=strict)
            print(f"\ncut={cut} strict={strict}  fit={len(fit):,} val={len(val):,} "
                  f"fit_meanY={fit.y.mean():.2f} val_meanY={val.y.mean():.2f}")
    fit, val = split(tr, "2026-09-12", strict=True)
    print("\n=== 基线1：全局常数（训练集分位数）===")
    for name, q in [("q90", .90), ("q95", .95), ("q97-24", None), ("q97", .97), ("q98-24", None)]:
        if name == "q97-24": T = np.full(len(val), fit.y.quantile(.97) - 24)
        elif name == "q98-24": T = np.full(len(val), fit.y.quantile(.98) - 24)
        else: T = np.full(len(val), fit.y.quantile(q))
        print(name, "T=", round(T[0], 1), end=" "); score_detail(val.lgs_company_nm, val.y, T, verbose=False)
    print("\n=== 基线2：按服务商常数 q97-24 / q90 ===")
    for q in [.90, .95, .97]:
        m = fit.groupby("lgs_company_nm").y.quantile(q) - 24
        T = val.lgs_company_nm.map(m).to_numpy(float)
        print("LSP_q%.2f-24" % q, end=" "); score_detail(val.lgs_company_nm, val.y, T, verbose=True)
    print("\n=== 基线3：按服务商×渠道 经验 q97-24（分层回退）===")
    grp = fit.groupby(["lgs_company_nm", "shpp_chnl"]).y.agg(["size", lambda s: s.quantile(.97)])
    grp.columns = ["n", "q97"]
    par = fit.groupby("lgs_company_nm").y.quantile(.97)
    key = pd.MultiIndex.from_arrays([val.lgs_company_nm, val.shpp_chnl])
    qg = grp.q97.reindex(key).to_numpy(float)
    qp = val.lgs_company_nm.map(par).to_numpy(float)
    ng = grp.n.reindex(key).fillna(0).to_numpy(float)
    w = ng / (ng + 3000)
    T = (w * qg + (1 - w) * qp) - 24
    score_detail(val.lgs_company_nm, val.y, T, verbose=True)
