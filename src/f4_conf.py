"""F4 方案 C（轻量高收益）：L2 均值 + 组级形状 + 时间留出窗口 Conformal 逐组校准。

与 f4_run.py 的区别：把校准窗口从"随机同分布留出"改为"时间上靠后的留出"，
使形状估计与经验校准都面对未来期数据；再用逐服务商加性位移把 F 口径约束
钉回真实标签口径。只训练 1 个 L2 模型，全流程约 3~5 分钟。
"""
import os, sys, time, argparse, pickle, json
import numpy as np, pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f4_common as C
import f4_model as M
import f4_run as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "work", "artifacts")


def build(cut, strict, tag, conf_days=10, calib_frac=.12, half_life=0, ipcw=True):
    t0 = time.time()
    tr = pd.read_parquet(os.path.join(ROOT, "work", "cache", "train.parquet"))
    te = pd.read_parquet(os.path.join(ROOT, "work", "cache", "test.parquet"))
    final = (cut == "final")
    if final:
        fit, val = tr.copy(), None
        C_ts = int(tr.pay_ts.max()) + 1
        horizon = (tr.sign_ts.max() - tr.pay_ts.min()) / 3600.0
    else:
        fit, val = C.split(tr, cut, strict=strict)
        C_ts = C.cut_ts(cut)
        horizon = ((C_ts if strict else fit.sign_ts.max()) - fit.pay_ts.min()) / 3600.0
    conf_thr = C_ts - conf_days * 86400

    hist = M.build_hist(fit)
    Xf = M.make_features(fit, hist)
    Xt = M.make_features(te, hist)
    if val is not None:
        Xv = M.make_features(val, hist)
        R.align_categories(Xf, Xv, Xt)
    else:
        R.align_categories(Xf, Xt)

    pay = fit.pay_ts.to_numpy()
    conf_mask = (pay >= conf_thr) & (pay < C_ts)
    older = np.where(~conf_mask)[0]
    rng = np.random.default_rng(2026)
    shape_sel = rng.choice(older, size=int(len(older) * calib_frac), replace=False)
    shape_mask = np.zeros(len(fit), bool); shape_mask[shape_sel] = True
    train_mask = (~shape_mask) & (~conf_mask)
    print(f"[cfit] fit={len(fit):,} train={train_mask.sum():,} shape={shape_mask.sum():,} "
          f"conf={conf_mask.sum():,}  X={Xf.shape}  horizon={horizon:.0f}h", flush=True)

    r = fit.resid_h.to_numpy("float32")
    w_rec = (R.recency_weight(pay, half_life) if half_life > 0 else np.ones(len(fit), "float32"))
    w_ipc = M.ipcw_weights(fit.y.to_numpy(float), horizon) if ipcw else np.ones(len(fit))
    sw = (w_rec * w_ipc).astype("float32")

    model = lgb.LGBMRegressor(**R.LGB_PARAMS)
    model.fit(Xf.loc[train_mask], r[train_mask], sample_weight=sw[train_mask],
              categorical_feature="auto")
    print(f"[cfit] model {time.time()-t0:.0f}s", flush=True)

    def mu_of(mask, X):
        return model.predict(X.loc[mask]).astype("float32") + fit.lag_h.to_numpy("float32")[mask]

    mu_shape = mu_of(shape_mask, Xf)
    e = r[shape_mask] - (mu_shape - fit.lag_h.to_numpy("float32")[shape_mask])
    shape = M.build_shape(fit.loc[shape_mask], e, (w_ipc[shape_mask] * w_rec[shape_mask]).astype("float32"))
    print(f"[cfit] shape {time.time()-t0:.0f}s", flush=True)

    out = dict(model=model, shape=shape, hist=hist, tag=tag, cut=cut, strict=strict,
               horizon=horizon, Xcols=list(Xf.columns))
    frames = {}
    if val is not None:
        frames["val"] = (val, Xv, None)
    frames["test"] = (te, Xt, None)
    for name, (df, X, _) in frames.items():
        mu = (model.predict(X).astype("float32") + df.lag_h.to_numpy("float32")).astype("float64")
        np.save(os.path.join(ART, f"cmu_{tag}_{name}.npy"), mu)
        keep = ["lgs_company_nm", "shpp_chnl", "mode_category", "lag_h"] + \
               (["y"] if "y" in df.columns else []) + (["pkg_no"] if "pkg_no" in df.columns else [])
        df[keep].to_parquet(os.path.join(ART, f"cdf_{tag}_{name}.parquet"), index=False)
    # 校准窗口的 Q / S 需要特征与 mu
    mu_conf = mu_of(conf_mask, Xf)
    np.save(os.path.join(ART, f"cmu_{tag}_conf.npy"), mu_conf.astype("float64"))
    fit.loc[conf_mask, ["lgs_company_nm", "shpp_chnl", "mode_category", "lag_h", "y"]].to_parquet(
        os.path.join(ART, f"cdf_{tag}_conf.parquet"), index=False)
    with open(os.path.join(ART, f"cmeta_{tag}.pkl"), "wb") as f:
        pickle.dump(out, f)
    # 保存 shape 供后续 Q 计算（形状参数在 tune 时再定）
    print(f"[cfit] saved {tag}, total {time.time()-t0:.0f}s", flush=True)


def load(tag):
    return pickle.load(open(os.path.join(ART, f"cmeta_{tag}.pkl"), "rb"))


def QS(df, shape, cfg, name):
    stem = f"cQS_{cfg['tag']}_{name}_{cfg['shape_k']}_{cfg['cold_inflate']}_{cfg['shape_scale']}"
    fq, fs = os.path.join(ART, stem + "_q.npy"), os.path.join(ART, stem + "_s.npy")
    if os.path.exists(fq) and os.path.exists(fs):
        return np.load(fq, mmap_mode="r"), np.load(fs, mmap_mode="r")
    Q = M.shape_for_rows(df, shape, cfg["shape_k"], cfg["cold_inflate"], cfg["shape_scale"])
    S = M._severe_prob(Q)
    np.save(fq, Q); np.save(fs, S)
    return Q, S


def base_T(df, mu, shape, cfg, name):
    Q, S = QS(df, shape, cfg, name)
    T, _ = M.optimize_all(df, mu, Q, cfg, S=S)
    return T


def conformal(df, T, cal_cov, cal_sev, grid=np.arange(-60, 121, 2.0)):
    y = df.y.to_numpy(float); g = df.lgs_company_nm.to_numpy()
    delta = {}
    for gg in np.unique(g):
        m = g == gg; yy, tt = y[m], T[m]
        best = None
        for d in grid:
            cov = (yy <= tt + d).mean(); sev = ((yy - tt - d) > 24).mean()
            if cov >= cal_cov and sev <= cal_sev:
                if best is None or (tt + d).mean() < best[1]:
                    best = (float(d), float((tt + d).mean()), float(cov), float(sev))
        if best is None:
            sev_all = ((yy[None, :] - tt[None, :] - grid[:, None]) > 24).mean(1)
            d = float(grid[np.argmin(np.abs(sev_all - cal_sev))])
            best = (d, float((tt + d).mean()), float((yy <= tt + d).mean()),
                    float(((yy - tt - d) > 24).mean()))
        delta[gg] = best
    return delta


def apply_delta(df, T, delta):
    return np.maximum(T + df.lgs_company_nm.map({k: v[0] for k, v in delta.items()}).to_numpy(float), 1.0)


def tune(tag):
    meta = load(tag)
    conf = pd.read_parquet(os.path.join(ART, f"cdf_{tag}_conf.parquet"))
    val = pd.read_parquet(os.path.join(ART, f"cdf_{tag}_val.parquet"))
    mu_c = np.load(os.path.join(ART, f"cmu_{tag}_conf.npy"))
    mu_v = np.load(os.path.join(ART, f"cmu_{tag}_val.npy"))
    rows = []
    for sk, ci, ss in [(800, 1.0, 1.05), (800, 1.1, 1.05), (2000, 1.0, 1.0)]:
        for tc, ts in [(0.90, .030), (0.905, .027)]:
            cfg = dict(tag=tag, shape_k=sk, cold_inflate=ci, shape_scale=ss,
                       target_cov=tc, target_sev=ts)
            T_c = base_T(conf, mu_c, meta["shape"], cfg, "conf")
            T_v = base_T(val, mu_v, meta["shape"], cfg, "val")
            for cc, cs in [(0.90, .030), (0.905, .025), (0.91, .022), (0.915, .020)]:
                delta = conformal(conf, T_c, cc, cs)
                T = apply_delta(val, T_v, delta)
                res = C.score_detail(val.lgs_company_nm, val.y, T, verbose=False)
                rows.append(dict(sk=sk, ci=ci, ss=ss, tc=tc, ts=ts, cc=cc, cs=cs,
                                 A=res["A"], B=res["B"], ME=res["ME"],
                                 pon=res["pen_ontime"], psev=res["pen_severe"],
                                 meanT=res["meanT"],
                                 dbar=float(np.mean([v[0] for v in delta.values()]))))
        print(f"  done shape=({sk},{ci},{ss}) best so far A={min(r['A'] for r in rows):.2f}", flush=True)
    out = pd.DataFrame(rows).sort_values("A")
    out.to_csv(os.path.join(ART, f"ctune_{tag}.csv"), index=False)
    print("\nBEST:\n" + out.head(12).round(3).to_string(index=False))
    return out


def final(tag, cfg, outname):
    meta = load(tag)
    conf = pd.read_parquet(os.path.join(ART, f"cdf_{tag}_conf.parquet"))
    te = pd.read_parquet(os.path.join(ART, f"cdf_{tag}_test.parquet"))
    mu_c = np.load(os.path.join(ART, f"cmu_{tag}_conf.npy"))
    mu_t = np.load(os.path.join(ART, f"cmu_{tag}_test.npy"))
    T_c = base_T(conf, mu_c, meta["shape"], cfg, "conf")
    T_t = base_T(te, mu_t, meta["shape"], cfg, "test")
    delta = conformal(conf, T_c, cfg["cal_cov"], cfg["cal_sev"])
    T = apply_delta(te, T_t, delta)
    print("[cfinal] deltas:", {k: (round(v[0], 1), round(v[2], 4), round(v[3], 4))
                              for k, v in sorted(delta.items())}, flush=True)
    sub = pd.DataFrame({"pkg_no": te.pkg_no, "pred_hours": np.round(T, 4)})
    fp = os.path.join(ROOT, outname); sub.to_csv(fp, index=False)
    print(f"[cfinal] wrote {fp} n={len(sub):,} meanT={T.mean():.2f} min={T.min():.2f} max={T.max():.2f}")
    return sub


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "tune", "final"])
    ap.add_argument("--cut", default="2026-09-12")
    ap.add_argument("--strict", type=int, default=0)
    ap.add_argument("--tag", default="c1")
    ap.add_argument("--conf-days", type=int, default=10)
    ap.add_argument("--half-life", type=float, default=0)
    ap.add_argument("--out", default="submission.csv")
    a = ap.parse_args()
    if a.cmd == "fit":
        build(a.cut, bool(a.strict), a.tag, conf_days=a.conf_days, half_life=a.half_life)
    elif a.cmd == "tune":
        tune(a.tag)
    else:
        b = pd.read_csv(os.path.join(ART, f"ctune_{a.tag}.csv")).iloc[0]
        cfg = dict(tag=a.tag, shape_k=int(b.sk), cold_inflate=float(b.ci), shape_scale=float(b.ss),
                   target_cov=float(b.tc), target_sev=float(b.ts),
                   cal_cov=float(b.cc), cal_sev=float(b.cs))
        print("[cfinal] cfg", cfg, flush=True)
        final(a.tag, cfg, a.out)
