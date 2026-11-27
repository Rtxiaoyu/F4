"""F4 Step1b: 数据探查报告（分布 / 服务商 / 时间趋势 / 删失 / 环节 / 冷启动）"""
import os, json
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
tr = pd.read_parquet(os.path.join(CACHE, "train.parquet"))
te = pd.read_parquet(os.path.join(CACHE, "test.parquet"))
print("train", tr.shape, "test", te.shape)

print("\n=== 1. label 全局分位数 ===")
print(tr.y.describe(percentiles=[.01,.05,.1,.25,.5,.75,.9,.95,.97,.99,.995,.999]).to_string())

print("\n=== 2. 按服务商 ===")
g = tr.groupby("lgs_company_nm").agg(n=("y","size"), mean=("y","mean"), std=("y","std"),
      p50=("y", lambda s: s.quantile(.5)), p90=("y", lambda s: s.quantile(.9)),
      p95=("y", lambda s: s.quantile(.95)), p97=("y", lambda s: s.quantile(.97)),
      p99=("y", lambda s: s.quantile(.99)), p999=("y", lambda s: s.quantile(.999)))
g["test_n"] = te.groupby("lgs_company_nm").size().reindex(g.index).values
print(g.round(2).to_string())

print("\n=== 3. 支付日 / 签收日 与删失 ===")
tr["pay_day"] = pd.to_datetime(tr.pay_ts, unit="s", origin="2026-01-01").dt.date
tr["sign_day"] = pd.to_datetime(tr.sign_ts, unit="s", origin="2026-01-01").dt.date
d = tr.groupby("pay_day").agg(n=("y","size"), mean=("y","mean"), p50=("y","median"),
      p90=("y",lambda s:s.quantile(.9)), p97=("y",lambda s:s.quantile(.97)),
      p99=("y",lambda s:s.quantile(.99)))
print(d.round(1).to_string())
print("\n签收日范围:", tr.sign_day.min(), tr.sign_day.max())
print("最后 10 个签收日计数:"); print(tr.sign_day.value_counts().sort_index().tail(12).to_string())

print("\n=== 4. 决策时点已知的时间差 ===")
print("lag_h = issue-pay:"); print(tr.lag_h.describe(percentiles=[.01,.1,.25,.5,.75,.9,.95,.99,.999]).to_string())
print("resid_h = sign-issue:"); print(tr.resid_h.describe(percentiles=[.01,.1,.25,.5,.75,.9,.95,.99,.999]).to_string())
print("lag 与 y 相关系数:", np.corrcoef(tr.lag_h, tr.y)[0,1].round(4))
print("y - lag - resid 一致性 max abs:", (tr.y - tr.lag_h - tr.resid_h).abs().max())
print("负 lag 占比:", (tr.lag_h<0).mean(), " 负 resid 占比:", (tr.resid_h<0).mean())

print("\n=== 5. 类别基数 & 测试集新编码 ===")
cats = ["shpp_prvn_nm","shpp_city_nm","stk_cate_tp_nm","shpp_chnl","lgs_company_nm",
        "combine_flag","combine_type","start_airport_cd","end_airport_cd","mode_category",
        "business_tp","operation_type","route_cat","sale_area","shpp_post_no"]
for c in cats:
    a, b = set(tr[c].unique()), set(te[c].unique())
    new = b - a
    tn = te[c].isin(new).sum()
    print(f"{c:20s} train={len(a):7d} test={len(b):7d} new={len(new):7d} new_rows={tn:7d} ({tn/len(te)*100:.2f}%)")

print("\n=== 6. 数值字段 ===")
print(tr[["pkg_goods_cnt","weight"]].describe(percentiles=[.01,.5,.9,.99,.999]).to_string())
print("test weight mean", te.weight.mean(), "train", tr.weight.mean())

print("\n=== 7. 环节覆盖与四段耗时（相对 pay，小时）===")
stage = [c for c in tr.columns if c.startswith("s_")]
print(pd.DataFrame({"nonnull_pct": (tr[stage].notna().mean()*100).round(1),
                    "p50": tr[stage].quantile(.5).round(1),
                    "p90": tr[stage].quantile(.9).round(1)}).to_string())
seg = pd.DataFrame({
    "warehouse": tr.s_out - tr.lag_h,
    "firstmile": tr.s_dest - tr.s_out,
    "customs": tr.s_release - tr.s_customs,
    "lastmile": tr.y - tr.s_dest,
})
print("\n四段耗时 (仅非空、正值的中位数):")
print(seg.apply(lambda s: s[(s>0)&(s<1000)].quantile([.1,.5,.9,.97])).round(1).to_string())
print("\n各服务商四段中位数:")
tmp = pd.concat([tr[["lgs_company_nm"]], seg], axis=1)
print(tmp.groupby("lgs_company_nm").apply(lambda x: pd.Series({
  "wh": x.warehouse[(x.warehouse>0)&(x.warehouse<1000)].median(),
  "fm": x.firstmile[(x.firstmile>0)&(x.firstmile<1000)].median(),
  "cu": x.customs[(x.customs>0)&(x.customs<1000)].median(),
  "lm": x.lastmile[(x.lastmile>0)&(x.lastmile<1000)].median()}), include_groups=False).round(1).to_string())

print("\n=== 8. 关键组合基数 ===")
for keys in [["lgs_company_nm","shpp_chnl"],["shpp_chnl"],["lgs_company_nm","shpp_prvn_nm"],
             ["shpp_chnl","shpp_prvn_nm"],["stk_cate_tp_nm","shpp_chnl"]]:
    print(keys, "train combos", tr.groupby(keys).ngroups)
PY = None
