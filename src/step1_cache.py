"""F4 Step1: 分批读取 3.3GB 训练集 / 173MB 测试集，生成紧凑 parquet 缓存。

决策时点可用字段原样保留；环节时间戳只转成相对 pay_time 的小时差（float32），
仅用于"历史聚合统计"，绝不作为单包裹输入特征。
"""
import os, time
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "cache")
os.makedirs(OUT, exist_ok=True)

BASE = ["pkg_no", "pkg_goods_cnt", "weight", "shpp_country_nm", "shpp_prvn_nm",
        "shpp_city_nm", "stk_cate_tp_nm", "shpp_chnl", "lgs_company_nm",
        "combine_flag", "combine_type", "start_airport_cd", "end_airport_cd",
        "mode_category", "pay_mthd", "business_tp", "operation_type", "route_cat",
        "sale_area", "send_country_nm", "shpp_post_no", "pay_time", "issue_time"]
# 关键链路节点：仓内 / 头程 / 清关 / 尾程
STAGES = {
    "s_pack": "pack_time", "s_out": "goods_send_time",
    "s_takeoff": "takeoff_time", "s_unload": "arrived_unload_place_time",
    "s_truck": "tran_arrival_time", "s_customs": "customs_clear_time",
    "s_release": "fully_released_time", "s_dest": "arrive_time",
    "s_lmhub": "arriving_lm_hub", "s_accept": "accept_time",
    "s_outsend": "outsend_time",
}
TRAIN_USECOLS = BASE + ["sign_time", "y_total_hours"] + list(STAGES.values())
CATCOLS = [c for c in BASE if c not in ("pkg_no", "pkg_goods_cnt", "weight", "pay_time", "issue_time")]

EPOCH = np.datetime64("2026-01-01T00:00:00")
SEC = np.timedelta64(1, "s")


def to_sec(s):
    """datetime 字符串 -> 相对 2026-01-01 的 int32 秒（本地时间轴，仅用于差值）。"""
    v = pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S", errors="coerce").to_numpy("datetime64[s]")
    return ((v - EPOCH) / SEC).astype("float64")  # NaN 保留为 nan


def convert(chunk, is_train):
    pay = to_sec(chunk["pay_time"])
    iss = to_sec(chunk["issue_time"])
    out = pd.DataFrame(index=chunk.index)
    out["pkg_no"] = chunk["pkg_no"].astype(str)
    out["pkg_goods_cnt"] = chunk["pkg_goods_cnt"].astype("int32")
    out["weight"] = chunk["weight"].astype("float32")
    for c in CATCOLS:
        out[c] = chunk[c].fillna("__NA__").astype(str)
    out["pay_ts"] = np.round(pay).astype("int32")
    out["issue_ts"] = np.round(iss).astype("int32")
    out["lag_h"] = ((iss - pay) / 3600.0).astype("float32")
    # 决策时点的时间特征
    pay_dt = pd.to_datetime(pay, unit="s", origin="2026-01-01")
    iss_dt = pd.to_datetime(iss, unit="s", origin="2026-01-01")
    out["pay_dow"] = pay_dt.dayofweek.astype("int8")
    out["pay_hour"] = pay_dt.hour.astype("int8")
    out["issue_dow"] = iss_dt.dayofweek.astype("int8")
    out["issue_hour"] = iss_dt.hour.astype("int8")
    out["pay_dayidx"] = ((pay / 86400.0)).astype("float32")   # 相对 1/1 的天序号
    if is_train:
        sign = to_sec(chunk["sign_time"])
        out["sign_ts"] = np.round(sign).astype("int32")
        out["y"] = chunk["y_total_hours"].astype("float32")
        out["resid_h"] = ((sign - iss) / 3600.0).astype("float32")
        for k, src in STAGES.items():
            out[k] = ((to_sec(chunk[src]) - pay) / 3600.0).astype("float32")
    return out


def build(path, is_train, name, chunksize=400_000):
    t0 = time.time()
    parts, n = [], 0
    for i, ch in enumerate(pd.read_csv(path, usecols=TRAIN_USECOLS if is_train else BASE,
                                       chunksize=chunksize, low_memory=False)):
        parts.append(convert(ch, is_train))
        n += len(ch)
        if i % 5 == 0:
            print(f"  {name}: {n:,} rows, {time.time()-t0:.1f}s", flush=True)
    df = pd.concat(parts, ignore_index=True)
    fp = os.path.join(OUT, name + ".parquet")
    df.to_parquet(fp, index=False, compression="zstd")
    print(f"  {name} DONE {len(df):,} rows -> {fp}  {os.path.getsize(fp)/1e6:.1f} MB, {time.time()-t0:.1f}s", flush=True)
    return df


if __name__ == "__main__":
    build(os.path.join(DATA, "train_202608_0920.csv"), True, "train")
    build(os.path.join(DATA, "test_202609.csv"), False, "test")
