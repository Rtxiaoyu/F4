"""F4「包裹何时到？」一键复现入口。

用法（在仓库根目录下）：
    python src/reproduce.py

流程：原始 CSV → parquet 缓存 → 全量重训 → 逐服务商 CV 分档膨胀 + 尾部漂移加码 → 生成 submission.csv → 校验格式。
全程只依赖 data/ 下的两份原始 CSV（需自行下载题包数据放入 data/），输出与官方提交格式一致。
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
DATA = os.path.join(ROOT, "data")
PY = sys.executable  # 用当前解释器，保证依赖一致


def run(cmd):
    print("\n$ " + cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd=ROOT)
    if r.returncode != 0:
        print(f"[FAIL] 命令退出码 {r.returncode}: {cmd}")
        sys.exit(1)


def main():
    # 0. 前置检查
    for f in ["train_202608_0920.csv", "test_202609.csv"]:
        p = os.path.join(DATA, f)
        assert os.path.exists(p), f"缺少原始数据 {p}，请将题包 data/ 下的 CSV 放入仓库 data/ 目录"

    # 1. 原始 CSV -> parquet 缓存（约 40s）
    run(f'"{PY}" src/step1_cache.py')

    # 2. 全量训练 + 生成最终模型产物（约 80s）
    run(f'"{PY}" src/f4_run.py fit --cut final --tag final --half-life 30')

    # 3. 用最终配置（逐服务商 CV 分档膨胀 + 尾部漂移加码）输出 submission.csv
    run(f'"{PY}" src/f4_final2.py')

    # 4. 格式校验（对照官方 score.py 的校验逻辑）
    run(f'"{PY}" src/verify_submission.py results/submission.csv')

    print("\n[OK] 复现完成，产物：")
    print("  results/submission.csv          —— 911,415 行预测结果（pkg_no, pred_hours）")
    print("  cache/train.parquet / test.parquet —— 紧凑缓存")
    print("  artifacts/model_final.pkl 等      —— 模型与形状产物")


if __name__ == "__main__":
    main()
