# -*- coding: utf-8 -*-
"""
3_CV_Testing.py
先留出测试集，再对训练集做 K 折交叉验证；输出到 Data Splitting/3_CV_Testing/
"""
import argparse, json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold

# ---------------- 通用路径控制 ----------------
BASE_DIR = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description="Cross-Validation with Holdout Test")
ap.add_argument("--input", default="DATA.xlsx")
ap.add_argument("--target", default=None, help="分类任务标签列（可选，用于分层）")
ap.add_argument("--test_size", type=float, default=0.2)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--output_root", default="Data Splitting")
args = ap.parse_args()

input_path = Path(args.input)
if not input_path.is_absolute():
    input_path = BASE_DIR / input_path
if not input_path.exists():
    print(f"[警告] 未找到输入文件: {input_path}")
    exit(1)

script_name = Path(__file__).stem
output_dir = (BASE_DIR / args.output_root / script_name).resolve()
output_dir.mkdir(parents=True, exist_ok=True)
print(f"[INFO] 输出路径: {output_dir}")

# ---------------- 主逻辑 ----------------
def read_table(p):
    suf = Path(p).suffix.lower()
    if suf in (".xlsx", ".xls"): return pd.read_excel(p)
    if suf == ".csv": return pd.read_csv(p)
    raise ValueError(f"不支持的文件类型: {suf}")

df = read_table(input_path)

strat = None
if args.target and args.target in df.columns:
    y = df[args.target]
    if y.dtype == "object" or y.nunique() <= 20:
        strat = y

train_df, test_df = train_test_split(df, test_size=args.test_size, random_state=args.seed, stratify=strat)
test_df.to_csv(output_dir / "test.csv", index=False)

if strat is not None:
    skf = StratifiedKFold(n_splits=args.k, shuffle=True, random_state=args.seed)
    splits = skf.split(train_df, train_df[args.target])
else:
    kf = KFold(n_splits=args.k, shuffle=True, random_state=args.seed)
    splits = kf.split(train_df)

folds = []
for i, (tr_idx, va_idx) in enumerate(splits, start=1):
    tr = train_df.iloc[tr_idx]
    va = train_df.iloc[va_idx]
    tr.to_csv(output_dir / f"fold_{i}_train.csv", index=False)
    va.to_csv(output_dir / f"fold_{i}_valid.csv", index=False)
    folds.append({"fold": i, "train_rows": len(tr), "valid_rows": len(va)})

json.dump({
    "method": "Cross-Validation-Testing",
    "input": str(input_path),
    "rows_total": len(df),
    "rows_train_total": len(train_df),
    "rows_test": len(test_df),
    "k": args.k,
    "seed": args.seed,
    "target": args.target,
    "stratified": strat is not None,
    "folds": folds
}, open(output_dir / "summary.json", "w"), indent=2, ensure_ascii=False)
print(f"[OK] Saved to: {output_dir}")
