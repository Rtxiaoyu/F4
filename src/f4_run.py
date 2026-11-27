"""F4 训练 / 调参 / 提交 驱动程序。

用法：
  python work/f4_run.py fit  --cut 2026-09-12 --strict 1 --tag v1
  python work/f4_run.py tune --tag v1
  python work/f4_run.py final --tag v1
"""
import os, sys, time, argparse, json, pickle
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f4_common as C
import f4_model as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = ROOT
ART = os.path.join(ROOT, "artifacts")
os.makedirs(ART, exist_ok=True)

LGB_PARAMS = dict(objective="regression", metric="l2", learning_rate=0.075,
                  num_leaves=63, max_depth=-1, max_bin=127, min_child_samples=800,
                  colsample_bytree=.85, subsample=.85, subsample_freq=1,
                  reg_lambda=5.0, n_estimators=420, n_jobs=-1, verbose=-1,
                  max_cat_threshold=64, cat_smooth=20, cat_l2=10)


def align_categories(*frames):
    catcols = [c for c in frames[0].columns if str(frames[0][c].dtype) == "category"]
    for c in catcols:
        cats = sorted(set().union(*[set(f[c].cat.categories) for f in frames]))
        dt = pd.CategoricalDtype(categories=cats)
        for f in frames:
            f[c] = f[c].astype(dt)
    return frames


def recency_weight(pay_ts, half_life_days=30):
    mx = pay_ts.max()
    return (0.5 ** ((mx - pay_ts) / 86400.0 / half_life_days)).astype("float32")


def do_fit(cut, strict, tag, ipcw=True, calib_frac=0.12, half_life=0,
           with_hist=True, with_dayidx=False):
    t0 = time.time()
    tr = pd.read_parquet(os.path.join(WORK, "cache", "train.parquet"))
    te = pd.read_parquet(os.path.join(WORK, "cache", "test.parquet"))
    if cut == "final":
        fit = tr.copy(); val = None
        horizon = (tr.sign_ts.max() - tr.pay_ts.min()) / 3600.0
    else:
        fit, val = C.split(tr, cut, strict=strict)
        # 严格切分：C 时刻之后签收的标签不可用；全信息切分：标签可延至数据整理日
        horizon = ((C.cut_ts(cut) if strict else fit.sign_ts.max()) - fit.pay_ts.min()) / 3600.0
    print(f"[fit] cut={cut} strict={strict} fit={len(fit):,} horizon={horizon:.0f}h", flush=True)

    hist = M.build_hist(fit) if with_hist else None
    Xf = M.make_features(fit, hist, with_time=True, with_dayidx=with_dayidx)
    if val is not None:
        Xv = M.make_features(val, hist, with_time=True, with_dayidx=with_dayidx)
        Xt = M.make_features(te, hist, with_time=True, with_dayidx=with_dayidx)
        align_categories(Xf, Xv, Xt)
    else:
        Xt = M.make_features(te, hist, with_time=True, with_dayidx=with_dayidx)
        align_categories(Xf, Xt)
    print(f"[fit] features={Xf.shape}  {time.time()-t0:.0f}s", flush=True)

    # 留出校准集：形状用样本外残差，避免模型过拟合导致尾部被低估
    rng = np.random.default_rng(2026)
    cal_mask = rng.random(len(fit)) < calib_frac
    tr_mask = ~cal_mask
    r = fit.resid_h.to_numpy("float32")
    w_rec = (recency_weight(fit.pay_ts.to_numpy(), half_life) if half_life > 0
             else np.ones(len(fit), "float32"))
    w_ipc = M.ipcw_weights(fit.y.to_numpy(float), horizon) if ipcw else np.ones(len(fit))
    sw = w_rec * w_ipc.astype("float32")
    print(f"[fit] train={tr_mask.sum():,} calib={cal_mask.sum():,}  meanweight={sw[tr_mask].mean():.3f}", flush=True)

    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(Xf.loc[tr_mask], r[tr_mask], sample_weight=sw[tr_mask],
              categorical_feature="auto")
    print(f"[fit] model trained {time.time()-t0:.0f}s", flush=True)
    fi = pd.Series(model.feature_importances_, index=Xf.columns).sort_values(ascending=False)
    print("[fit] top features:\n" + fi.head(20).to_string(), flush=True)

    cal = fit.loc[cal_mask]
    mu_cal = model.predict(Xf.loc[cal_mask]).astype("float32")
    e = r[cal_mask] - mu_cal
    w_shape = (w_ipc[cal_mask] * w_rec[cal_mask]).astype("float32")
    shape = M.build_shape(cal, e, w_shape)
    print(f"[fit] shape groups hi={len(shape['hi'])} md={len(shape['md'])} lo={len(shape['lo'])}  {time.time()-t0:.0f}s", flush=True)

    def prep(df, X, name):
        mu = model.predict(X).astype("float32")
        mu_total = (mu + df.lag_h.to_numpy("float32")).astype("float64")
        np.save(os.path.join(ART, f"mu_{tag}_{name}.npy"), mu_total)
        return mu_total

    if val is not None:
        prep(val, Xv, "val")
    prep(te, Xt, "test")
    with open(os.path.join(ART, f"model_{tag}.pkl"), "wb") as f:
        pickle.dump(dict(model=model, shape=shape, hist=hist, horizon=horizon,
                         cut=cut, strict=strict, ipcw=ipcw, half_life=half_life,
                         Xcols=list(Xf.columns), with_dayidx=with_dayidx), f)
    # cache raw frames for Q recomputation
    if val is not None:
        val[["lgs_company_nm", "shpp_chnl", "mode_category", "lag_h", "y"]].to_parquet(
            os.path.join(ART, f"val_{tag}.parquet"), index=False)
    te[["pkg_no", "lgs_company_nm", "shpp_chnl", "mode_category", "lag_h"]].to_parquet(
        os.path.join(ART, f"test_{tag}.parquet"), index=False)
    print(f"[fit] saved {tag}, total {time.time()-t0:.0f}s", flush=True)
    return tag


def get_QS(df, shape, cfg):
    stem = f"QS_{cfg['tag']}_{cfg['name']}_{cfg['shape_k']}_{cfg['cold_inflate']}_{cfg['shape_scale']}"
    fq = os.path.join(ART, stem + "_q.npy")
    fs = os.path.join(ART, stem + "_s.npy")
    if os.path.exists(fq) and os.path.exists(fs):
        return np.load(fq, mmap_mode="r"), np.load(fs, mmap_mode="r")
    Q = M.shape_for_rows(df, shape, cfg["shape_k"], cfg["cold_inflate"], cfg["shape_scale"])
    S = M._severe_prob(Q)
    np.save(fq, Q); np.save(fs, S)
    return Q, S


def do_tune(tag, cfg_base):
    """两阶段调参：先定形状超参，再定约束安全边际。"""
    art = load_art(tag)
    val = pd.read_parquet(os.path.join(ART, f"val_{tag}.parquet"))
    mu = np.load(os.path.join(ART, f"mu_{tag}_val.npy"))
    rows = []

    def run(sk, ci, ss, tc, ts):
        cfg = dict(tag=tag, name="val", shape_k=sk, cold_inflate=ci,
                   shape_scale=ss, target_cov=tc, target_sev=ts)
        Q, S = get_QS(val, art["shape"], cfg)
        T, _ = M.optimize_all(val, mu, Q, cfg, S=S)
        res = C.score_detail(val.lgs_company_nm, val.y, T, verbose=False)
        rows.append(dict(shape_k=sk, cold=ci, scale=ss, tc=tc, ts=ts,
                         A=res["A"], B=res["B"], ME=res["ME"],
                         pon=res["pen_ontime"], psev=res["pen_severe"], meanT=res["meanT"]))
        return res

    print("--- stage1: 形状超参 ---", flush=True)
    for sk in [800, 2000, 5000]:
        for ci in [1.0, 1.10]:
            for ss in [1.0, 1.05]:
                res = run(sk, ci, ss, 0.905, 0.027)
                print(f"  sk={sk:5d} ci={ci:.2f} ss={ss:.2f} A={res['A']:7.2f} B={res['B']:7.2f} "
                      f"ME={res['ME']:6.2f} pon={res['pen_ontime']:6.2f} psev={res['pen_severe']:6.2f}", flush=True)
    s1 = pd.DataFrame(rows).sort_values("A").iloc[0]
    sk, ci, ss = int(s1.shape_k), float(s1.cold), float(s1.scale)
    print(f"--- stage1 best: sk={sk} ci={ci} ss={ss} ---", flush=True)

    print("--- stage2: 约束安全边际 ---", flush=True)
    for tc, ts in [(0.900, .030), (.905, .028), (.910, .026), (.915, .024),
                   (.920, .022), (.925, .020), (.930, .018), (.90, .024), (.91, .030)]:
        res = run(sk, ci, ss, tc, ts)
        print(f"  tc={tc:.3f} ts={ts:.3f} A={res['A']:7.2f} B={res['B']:7.2f} "
              f"ME={res['ME']:6.2f} pon={res['pen_ontime']:6.2f} psev={res['pen_severe']:6.2f}", flush=True)
    out = pd.DataFrame(rows).sort_values("A")
    out.to_csv(os.path.join(ART, f"tune_{tag}.csv"), index=False)
    print("\nBEST:\n" + out.head(12).round(3).to_string(index=False))
    return out


def load_art(tag):
    with open(os.path.join(ART, f"model_{tag}.pkl"), "rb") as f:
        return pickle.load(f)


def do_final(tag, cfg, outname="submission.csv"):
    art = load_art(tag)
    te = pd.read_parquet(os.path.join(ART, f"test_{tag}.parquet"))
    mu = np.load(os.path.join(ART, f"mu_{tag}_test.npy"))
    Q, S = get_QS(te, art["shape"], cfg)
    T, info = M.optimize_all(te, mu, Q, cfg, S=S)
    print("[final] per-LSP calibration:", flush=True)
    for g, v in sorted(info.items()):
        print(f"  {g} n={v['n']:,} cov_est={v['cov']:.4f} sev_est={v['sev']:.4f} l2={v['l2']:.1f}")
    sub = pd.DataFrame({"pkg_no": te.pkg_no, "pred_hours": np.round(T, 4)})
    fp = os.path.join(ROOT, outname)
    sub.to_csv(fp, index=False)
    print(f"[final] wrote {fp}  n={len(sub):,}  meanT={T.mean():.2f} "
          f"min={T.min():.2f} max={T.max():.2f}")
    return sub


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "tune", "final"])
    ap.add_argument("--cut", default="2026-09-12")
    ap.add_argument("--strict", type=int, default=1)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--no-ipcw", action="store_true")
    ap.add_argument("--dayidx", type=int, default=0)
    ap.add_argument("--half-life", type=float, default=0)
    args = ap.parse_args()
    if args.cmd == "fit":
        do_fit(args.cut, bool(args.strict), args.tag, ipcw=not args.no_ipcw,
               half_life=args.half_life, with_dayidx=bool(args.dayidx))
    elif args.cmd == "tune":
        do_tune(args.tag, {})
    else:
        best = pd.read_csv(os.path.join(ART, f"tune_{args.tag}.csv")).iloc[0]
        cfg = dict(tag=args.tag, name="test", shape_k=int(best.shape_k),
                   cold_inflate=float(best.cold), shape_scale=float(best.scale),
                   target_cov=float(best.tc), target_sev=float(best.ts))
        print("[final] cfg", cfg)
        do_final(args.tag, cfg)
