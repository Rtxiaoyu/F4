"""F4 提交文件校验：pkg_no 精确匹配、无重复、pred_hours 为有限正数。"""
import sys
import numpy as np
import pandas as pd
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(path):
    te = pd.read_parquet(os.path.join(ROOT, "cache", "test.parquet"),
                         columns=["pkg_no"])
    p = pd.read_csv(path)
    errs = []
    if list(p.columns) != ["pkg_no", "pred_hours"]:
        errs.append("列应为 pkg_no,pred_hours，实际 " + str(list(p.columns)))
    if len(p) != len(te):
        errs.append(f"行数 {len(p)} 应等于测试集 {len(te)}")
    if p["pkg_no"].duplicated().any():
        errs.append("pkg_no 有重复")
    if set(p["pkg_no"]) != set(te["pkg_no"]):
        errs.append("pkg_no 集合与测试集不一致")
    v = pd.to_numeric(p["pred_hours"], errors="coerce")
    if not (np.isfinite(v) & (v > 0)).all():
        errs.append("pred_hours 须为有限正数")
    if errs:
        print("提交格式有问题：", "；".join(errs))
        sys.exit(1)
    print(f"[OK] {path} 校验通过：{len(p):,} 行，pred_hours 均值 {v.mean():.2f}、"
          f"min {v.min():.2f}、max {v.max():.2f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/submission.csv")
