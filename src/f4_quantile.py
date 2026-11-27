"""F4 方案 B：逐包裹分位数回归 + 分服务商一致性校准（Conformal）。

思路：渠道级经验形状只能刻画组间异方差；分位数回归直接学 Q_tau(r|x)，
把城市、邮编、重量、流入时点等强特征的条件尾部形状也用上。
再用"时间上靠后的留出窗口"对每个服务商做一次经验校准位移，
把未来时期的分布漂移 / 删失偏差吸收掉。
"""
import os, sys, time, argparse, pickle
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f4_common as C
import f4_model as M
import f4_run as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "work", "artifacts")
ALPHAS = [0.80, 0.88, 0.92, 0.95, 0.975, 0.99]


def qparams(alpha):
    p = dict(R.LGB_PARAMS)
    p.update(objective="quantile", alpha=alpha, metric="quantile",
             learning_rate=0.07, n_estimators=380, num_leaves=47,
             min_child_samples=1200)
    return p


def do_fit(cut, strict, tag, calib_frac=0.14, half_life=0, ipcw=True):
    t0 = time.time()
    tr = pd.read_parquet(os.path.join(ROOT, "work", "cache", "train.parquet"))
    te = pd.read_parquet(os.path.join(ROOT, "work", "cache", "test.parquet"))
    if cut == "final":
        fit, val = tr.copy(), None
        horizon = (tr.sign_ts.max() - tr.pay_ts.min()) / 3600.0
    else:
        fit, val = C.split(tr, cut, strict=strict)
        horizon = ((C.cut_ts(cut) if strict else fit.sign_ts.max()) - fit.pay_ts.min()) / 3600.0
    hist = M.build_hist(fit)
    Xf = M.make_features(fit, hist)
    Xt = M.make_features(te, hist)
    if val is not None:
        Xv = M.make_features(val, hist)
        R.align_categories(Xf, Xv, Xt)
    else:
        R.align_categories(Xf, Xt)
    print(f"[qfit] fit={len(fit):,} X={Xf.shape} horizon={horizon:.0f}h", flush=True)

    # 时间上最近的 calib_frac 作为一致性校准窗口；模型只用更早的数据训练
    thr = np.quantile(fit.pay_ts.to_numpy(), 1 - calib_frac)
    cal_mask = fit.pay_ts.to_numpy() >= thr
    trn_mask = ~cal_mask
    print(f"[qfit] train={trn_mask.sum():,} calib={cal_mask.sum():,} cal_from="
          f"{pd.to_datetime(thr, unit='s', origin='2026-01-01')}", flush=True)

    r = fit.resid_h.to_numpy("float32")
    w_rec = (R.recency_weight(fit.pay_ts.to_numpy(), half_life) if half_life > 0
             else np.ones(len(fit), "float32"))
    w_ipc = M.ipcw_weights(fit.y.to_numpy(float), horizon) if ipcw else np.ones(len(fit))
    sw = (w_rec * w_ipc).astype("float32")

    preds = {}
    for a in ALPHAS:
        m = lgb.LGBMRegressor(**qparams(a))
        m.fit(Xf.loc[trn_mask], r[trn_mask], sample_weight=sw[trn_mask],
              categorical_feature="auto")
        preds["cal"] = preds.get("cal", {})
        preds["cal"][a] = m.predict(Xf.loc[cal_mask]).astype("float32")
        if val is not None:
            preds["val"] = preds.get("val", {})
            preds["val"][a] = m.predict(Xv).astype("float32")
        preds["test"] = preds.get("test", {})
        preds["test"][a] = m.predict(Xt).astype("float32")
        print(f"[qfit] alpha={a} done {time.time()-t0:.0f}s", flush=True)

    np.savez_compressed(os.path.join(ART, f"qpred_{tag}.npz"),
                        **{f"{k}_{str(a).replace('.','p')}": v
                           for k, d in preds.items() for a, v in d.items()})
    cal = fit.loc[cal_mask]
    cal[["lgs_company_nm", "shpp_chnl", "mode_category", "lag_h", "y", "resid_h"]].to_parquet(
        os.path.join(ART, f"qcal_{tag}.parquet"), index=False)
    if val is not None:
        val[["lgs_company_nm", "shpp_chnl", "mode_category", "lag_h", "y", "resid_h"]].to_parquet(
            os.path.join(ART, f"qval_{tag}.parquet"), index=False)
    te[["pkg_no", "lgs_company_nm", "shpp_chnl", "mode_category", "lag_h"]].to_parquet(
        os.path.join(ART, f"qtest_{tag}.parquet"), index=False)
    with open(os.path.join(ART, f"qmeta_{tag}.pkl"), "wb") as f:
        pickle.dump(dict(alphas=ALPHAS, cut=cut, strict=strict, horizon=horizon,
                         calib_frac=calib_frac, half_life=half_life), f)
    print(f"[qfit] saved {tag} total {time.time()-t0:.0f}s", flush=True)


def load_pred(tag, name):
    z = np.load(os.path.join(ART, f"qpred_{tag}.npz"))
    return np.stack([z[f"{name}_{str(a).replace('.','p')}"] for a in ALPHAS], axis=1)


def build_curves(P):
    """(n, n_alpha) 分位数预测 -> (n, K) 的 TAU 网格分位数曲线。"""
    lo, hi = ALPHAS[0], ALPHAS[-1]
    Q = np.empty((len(P), M.K), "float32")
    for j, t in enumerate(M.TAU):
        if t <= lo:
            Q[:, j] = P[:, 0] - 25.0 * np.log(max(lo, 1e-3) / max(t, 1e-4))
        elif t >= hi:
            b = np.maximum((P[:, -1] - P[:, -2]) / np.log((1 - ALPHAS[-2]) / (1 - hi)), 5.0)
            Q[:, j] = P[:, -1] + b * np.log((1 - hi) / max(1 - t, 1e-4))
        else:
            k = np.searchsorted(ALPHAS, t)
            a0, a1 = ALPHAS[k - 1], ALPHAS[k]
            w = (t - a0) / (a1 - a0)
            Q[:, j] = (1 - w) * P[:, k - 1] + w * P[:, k]
    return np.maximum.accumulate(Q, axis=1)


def conformal(df, P, cfg):
    """在留出窗口上，对每个服务商求一个加性位移 delta，使经验约束达标且均值最小。"""
    Q = build_curves(P)
    mu = df.lag_h.to_numpy("float64")
    S = M._severe_prob(Q)
    T, _ = M.optimize_all(df, mu, Q, cfg, S=S)     # F 口径下的基础解
    y = df.y.to_numpy("float64")
    g = df.lgs_company_nm.to_numpy()
    grids = np.arange(-60, 121, 2.0)
    delta = {}
    for gg in np.unique(g):
        m = g == gg
        yy, tt = y[m], T[m]
        best = None
        for d in grids:
            cov = (yy <= tt + d).mean()
            sev = ((yy - tt - d) > 24).mean()
            if cov >= cfg["cal_cov"] and sev <= cfg["cal_sev"]:
                if best is None or (tt + d).mean() < best[1]:
                    best = (d, (tt + d).mean(), cov, sev)
        if best is None:
            d = grids[np.argmin(np.abs(((yy[None, :] - tt[None, :] - grids[:, None]) > 24).mean(1) - cfg["cal_sev"]))]
            best = (d, (tt + d).mean(), (yy <= tt + d).mean(), ((yy - tt - d) > 24).mean())
        delta[gg] = best
    return delta, T


def predict(df, P, cfg, delta=None):
    Q = build_curves(P)
    mu = df.lag_h.to_numpy("float64")
    S = M._severe_prob(Q)
    T, info = M.optimize_all(df, mu, Q, cfg, S=S)
    if delta is not None:
        T = T + df.lgs_company_nm.map({k: v[0] for k, v in delta.items()}).to_numpy("float64")
    return np.maximum(T, 1.0), info


def do_tune(tag):
    meta = pickle.load(open(os.path.join(ART, f"qmeta_{tag}.pkl"), "rb"))
    cal = pd.read_parquet(os.path.join(ART, f"qcal_{tag}.parquet"))
    val = pd.read_parquet(os.path.join(ART, f"qval_{tag}.parquet"))
    Pc, Pv = load_pred(tag, "cal"), load_pred(tag, "val")
    rows = []
    for tc, ts in [(0.90, .030), (0.90, .025), (0.905, .025), (0.91, .022), (0.915, .020)]:
        for cc, cs in [(0.90, .030), (0.90, .025), (0.905, .025), (0.91, .022), (0.915, .020)]:
            cfg = dict(target_cov=tc, target_sev=ts, cal_cov=cc, cal_sev=cs)
            delta, _ = conformal(cal, Pc, cfg)
            T, _ = predict(val, Pv, cfg, delta)
            res = C.score_detail(val.lgs_company_nm, val.y, T, verbose=False)
            rows.append(dict(tc=tc, ts=ts, cc=cc, cs=cs, A=res["A"], B=res["B"],
                             ME=res["ME"], pon=res["pen_ontime"], psev=res["pen_severe"],
                             meanT=res["meanT"], dmean=np.mean(list(v[0] for v in delta.values()))))
            print(f"  tc={tc:.3f} ts={ts:.3f} cc={cc:.3f} cs={cs:.3f} A={res['A']:7.2f} "
                  f"B={res['B']:7.2f} ME={res['ME']:6.2f} pon={res['pen_ontime']:6.2f} "
                  f"psev={res['pen_severe']:6.2f} dbar={rows[-1]['dmean']:.1f}", flush=True)
    out = pd.DataFrame(rows).sort_values("A")
    out.to_csv(os.path.join(ART, f"qtune_{tag}.csv"), index=False)
    print("\nBEST:\n" + out.head(10).round(3).to_string(index=False))
    return out


def do_final(tag, cfg, outname):
    cal = pd.read_parquet(os.path.join(ART, f"qcal_{tag}.parquet"))
    te = pd.read_parquet(os.path.join(ART, f"qtest_{tag}.parquet"))
    Pc, Pt = load_pred(tag, "cal"), load_pred(tag, "test")
    delta, _ = conformal(cal, Pc, cfg)
    print("[qfinal] conformal deltas:", {k: (round(v[0], 1), round(v[2], 4), round(v[3], 4))
                                         for k, v in sorted(delta.items())}, flush=True)
    T, info = predict(te, Pt, cfg, delta)
    sub = pd.DataFrame({"pkg_no": te.pkg_no, "pred_hours": np.round(T, 4)})
    fp = os.path.join(ROOT, outname)
    sub.to_csv(fp, index=False)
    print(f"[qfinal] wrote {fp} n={len(sub):,} meanT={T.mean():.2f} min={T.min():.2f} max={T.max():.2f}")
    return sub


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "tune", "final"])
    ap.add_argument("--cut", default="2026-09-12")
    ap.add_argument("--strict", type=int, default=0)
    ap.add_argument("--tag", default="q1")
    ap.add_argument("--half-life", type=float, default=0)
    ap.add_argument("--out", default="submission.csv")
    args = ap.parse_args()
    if args.cmd == "fit":
        do_fit(args.cut, bool(args.strict), args.tag, half_life=args.half_life)
    elif args.cmd == "tune":
        do_tune(args.tag)
    else:
        best = pd.read_csv(os.path.join(ART, f"qtune_{args.tag}.csv")).iloc[0]
        cfg = dict(target_cov=float(best.tc), target_sev=float(best.ts),
                   cal_cov=float(best.cc), cal_sev=float(best.cs))
        print("[qfinal] cfg", cfg, flush=True)
        do_final(args.tag, cfg, args.out)
