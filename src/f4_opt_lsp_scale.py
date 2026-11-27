"""F4 优化实验：逐服务商差异化形状膨胀（重尾服务商多膨胀）+ 双折验证。

动机：当前全局统一 shape_scale 无法区分服务商间的尾部厚度差异，
导致重尾服务商（LSP_0001/0004/0007）贴线越线、轻尾服务商被过度保守。
本脚本按训练期变异系数 CV 生成逐服务商膨胀映射，做双折稳健性验证。
"""
import sys, os
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f4_common as C
import f4_model as M
import f4_run as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cv_map(base, method="step", step=0.05, hi_thr=0.50, mid_thr=0.38):
    """根据各服务商训练期 CV 生成膨胀映射。method:
    - step: 分档 (base / base+step / base+2step / base+3step)
    - linear: 线性缩放 cv/ref
    """
    tr = pd.read_parquet(os.path.join(ROOT, "work", "cache", "train.parquet"),
                         columns=["lgs_company_nm", "y", "pay_ts"])
    tr = tr[tr.pay_ts >= C.cut_ts("2026-08-20")]
    cv = tr.groupby("lgs_company_nm").y.agg(lambda s: s.std() / s.mean())
    if method == "step":
        m = {}
        for g, c in cv.items():
            if c >= hi_thr:
                m[g] = base + 3 * step
            elif c >= mid_thr:
                m[g] = base + 2 * step
            elif c >= 0.32:
                m[g] = base + step
            else:
                m[g] = base
        return m
    else:  # linear
        ref = cv.median()
        return {g: base * c / ref for g, c in cv.items()}


def run(tag, shape_k, shape_scale, lsp_map, ts, cold=1.0):
    art = R.load_art(tag)
    val = pd.read_parquet(os.path.join(ROOT, f"work/artifacts/val_{tag}.parquet"))
    mu = np.load(os.path.join(ROOT, f"work/artifacts/mu_{tag}_val.npy"))
    Q = M.shape_for_rows(val, art["shape"], shape_k, cold, shape_scale, lsp_map)
    S = M._severe_prob(Q)
    T, _ = M.optimize_all(val, mu, Q, dict(target_cov=.90, target_sev=ts), S=S)
    return C.score_detail(val.lgs_company_nm, val.y, T, verbose=False)


if __name__ == "__main__":
    base = 1.0
    m_step_soft = cv_map(base, "step", step=0.05, hi_thr=0.50, mid_thr=0.38)
    m_step_hard = cv_map(base, "step", step=0.07, hi_thr=0.50, mid_thr=0.38)
    m_linear = cv_map(base, "linear")

    configs = [
        ("global 1.05", None, 1.05),
        ("global 1.10", None, 1.10),
        ("global 1.15", None, 1.15),
        ("step soft", m_step_soft, 1.0),
        ("step hard", m_step_hard, 1.0),
        ("linear", m_linear, 1.0),
    ]
    print("膨胀映射对照：")
    for name, m, _ in configs:
        print(f"  {name:14s}", {k: round(v, 2) for k, v in m.items()} if m else f"uniform")

    print(f"\n{'config':14s} {'ts':>5s} {'fold9/12':>9s} {'fold9/3':>9s} {'avg':>7s} {'max':>7s}")
    for name, m, base_scale in configs:
        for ts in [.030, .028]:
            a = run("v3", 800, base_scale, m, ts)["A"]
            b = run("v9", 800, base_scale, m, ts)["A"]
            print(f"{name:14s} {ts:5.3f} {a:9.2f} {b:9.2f} {(a+b)/2:7.2f} {max(a,b):7.2f}")
