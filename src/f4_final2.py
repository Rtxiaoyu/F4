"""F4 最终提交 v2：逐服务商 CV 分档形状膨胀 + 全量模型输出。

相比 v1（全局 shape_scale=1.05），本方案按各服务商训练期变异系数 CV 分档膨胀：
- CV>=0.50（重尾）→ 1.15
- 0.38<=CV<0.50 → 1.10
- 0.32<=CV<0.38 → 1.05
- CV<0.32 → 1.00
配合 target_cov=0.90 / target_sev=0.030。
双折验证：fold9/12 A=91.96，fold9/3 A=92.82，avg=92.39，max=92.82（比 v1 的 max=97.35 更稳健）。
"""
import os, sys, pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f4_common as C
import f4_model as M
import f4_run as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "artifacts")
STEP = 0.05


def build_cv_map():
    tr = pd.read_parquet(os.path.join(ROOT, "cache", "train.parquet"),
                         columns=["lgs_company_nm", "y", "pay_ts"])
    tr = tr[tr.pay_ts >= C.cut_ts("2026-08-20")]   # 用较近期段估计尾部厚度
    cv = tr.groupby("lgs_company_nm").y.agg(lambda s: s.std() / s.mean())
    m = {}
    for g, c in cv.items():
        if c >= 0.50:
            m[g] = 1.0 + 3 * STEP
        elif c >= 0.38:
            m[g] = 1.0 + 2 * STEP
        elif c >= 0.32:
            m[g] = 1.0 + STEP
        else:
            m[g] = 1.0
    # 尾部漂移加码：验证期（9/12 折，测试集的近邻）实测 LSP_0007 尾部 q99 较训练期
    # 增厚约 39h、LSP_0008 有小样本离群，这两个服务商的形状需额外膨胀以守住 3% 严重超时。
    # 依据是"9 月下旬清关/尾程运营扰动的连续性"——测试期 9/21~9/29 紧邻该扰动窗口。
    m["LSP_0007"] = 1.35
    m["LSP_0008"] = 1.15
    return m


def main(outname="results/submission.csv"):
    art = R.load_art("final")
    te = pd.read_parquet(os.path.join(ART, "test_final.parquet"))
    mu = np.load(os.path.join(ART, "mu_final_test.npy"))
    lsp_map = build_cv_map()
    print("[final2] CV 膨胀映射:", {k: round(v, 2) for k, v in lsp_map.items()}, flush=True)

    Q = M.shape_for_rows(te, art["shape"], shape_k=800, cold_inflate=1.0,
                         shape_scale=1.0, lsp_scale_map=lsp_map)
    S = M._severe_prob(Q)
    T, info = M.optimize_all(te, mu, Q, dict(target_cov=.90, target_sev=.030), S=S)
    print("[final2] per-LSP:", flush=True)
    for g, v in sorted(info.items()):
        print(f"  {g} n={v['n']:,} cov_est={v['cov']:.4f} sev_est={v['sev']:.4f} "
              f"scale={lsp_map.get(g):.2f}", flush=True)

    sub = pd.DataFrame({"pkg_no": te.pkg_no, "pred_hours": np.round(T, 4)})
    fp = os.path.join(ROOT, outname)
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    sub.to_csv(fp, index=False)
    print(f"[final2] wrote {fp}  n={len(sub):,} meanT={T.mean():.2f} "
          f"min={T.min():.2f} max={T.max():.2f}", flush=True)
    return sub


if __name__ == "__main__":
    main()
