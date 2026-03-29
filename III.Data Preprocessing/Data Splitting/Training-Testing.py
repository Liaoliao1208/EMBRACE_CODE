# -*- coding: utf-8 -*-
"""
1_Training_Testing.py
单次训练-测试留出划分。
自动保存到 Data Splitting/1_Training_Testing/
默认读取当前目录的 DATA.xlsx。
"""
import argparse, json
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

# ---------------------- 通用路径控制 ----------------------
BASE_DIR = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description="Training-Testing Split")
ap.add_argument("--input", default="DATA.xlsx", help="输入文件（默认当前目录下 DATA.xlsx）")
ap.add_argument("--target", default=None, help="目标列（可空）")
ap.add_argument("--test_size", type=float, default=0.2)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--output_root", default="Data Splitting")
args = ap.parse_args()

# 输入文件路径（若非绝对路径则按脚本所在目录解释）
input_path = Path(args.input)
if not input_path.is_absolute():
    input_path = BASE_DIR / input_path

if not input_path.exists():
    print(f"[警告] 未找到输入文件: {input_path}")
    exit()

# 输出路径：Data Splitting/脚本名/
script_name = Path(__file__).stem
output_dir = (BASE_DIR / args.output_root / script_name).resolve()
output_dir.mkdir(parents=True, exist_ok=True)

print(f"[INFO] 当前脚本: {script_name}")
print(f"[INFO] 输入文件: {input_path}")
print(f"[INFO] 输出路径: {output_dir}")

# ---------------------- 主逻辑 ----------------------
def read_table(path):
    suf = Path(path).suffix.lower()
    if suf in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    if suf == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"不支持的文件类型: {suf}")

df = read_table(input_path)
print(f"[INFO] 数据加载完成: {len(df)} 行, {len(df.columns)} 列")

stratify = None
if args.target and args.target in df.columns:
    if df[args.target].dtype == "object" or df[args.target].nunique() <= 20:
        stratify = df[args.target]

train_df, test_df = train_test_split(
    df, test_size=args.test_size, random_state=args.seed, stratify=stratify
)
train_df.to_csv(output_dir / "train.csv", index=False)
test_df.to_csv(output_dir / "test.csv", index=False)

summary = {
    "method": "Training-Testing",
    "input": str(input_path),
    "rows_total": len(df),
    "rows_train": len(train_df),
    "rows_test": len(test_df),
    "test_size": args.test_size,
    "seed": args.seed,
    "target": args.target,
    "stratified": stratify is not None
}
json.dump(summary, open(output_dir / "summary.json", "w"), indent=2, ensure_ascii=False)
print(f"[OK] 结果已保存至: {output_dir}")
