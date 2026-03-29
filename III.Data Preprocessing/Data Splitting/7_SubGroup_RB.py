# -*- coding: utf-8 -*-
"""
2_PreTraining_Validation_Testing.py
预训练集 + 训练/验证/测试；输出到 Data Splitting/2_PreTraining_Validation_Testing/
"""
import argparse, json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------- 通用路径控制 ----------------
BASE_DIR = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description="(Pre-)Training-Validation-Testing Split")
ap.add_argument("--input", default="DATA.xlsx")
ap.add_argument("--target", default=None, help="分类任务标签列（可选，用于分层）")
ap.add_argument("--pretrain_size", type=float, default=0.0, help="预训练比例（0~0.9）")
ap.add_argument("--train_size", type=float, default=0.7, help="剩余部分中的训练比例")
ap.add_argument("--val_size", type=float, default=0.15)
ap.add_argument("--test_size", type=float, default=0.15)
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

assert 0 <= args.pretrain_size < 0.9
rest = 1 - args.pretrain_size
assert abs(rest - (args.train_size + args.val_size + args.test_size)) < 1e-6, "train+val+test 必须等于 1-pretrain"

df = read_table(input_path)
stratify_col = None
if args.target and args.target in df.columns and (df[args.target].dtype == "object" or df[args.target].nunique() <= 20):
    stratify_col = df[args.target]

# 预训练
if args.pretrain_size > 0:
    pretrain_df, remain_df = train_test_split(df, test_size=rest, random_state=args.seed, stratify=stratify_col)
else:
    pretrain_df = df.iloc[0:0].copy()
    remain_df = df

# 剩余 -> test
test_ratio_on_remain = args.test_size / rest
strat_remain = remain_df[args.target] if stratify_col is not None else None
tmp_df, test_df = train_test_split(remain_df, test_size=test_ratio_on_remain, random_state=args.seed, stratify=strat_remain)

# tmp -> train/val
val_ratio_on_tmp = args.val_size / (rest - args.test_size)
strat_tmp = tmp_df[args.target] if stratify_col is not None else None
train_df, val_df = train_test_split(tmp_df, test_size=val_ratio_on_tmp, random_state=args.seed, stratify=strat_tmp)

if len(pretrain_df): pretrain_df.to_csv(output_dir / "pretrain.csv", index=False)
train_df.to_csv(output_dir / "train.csv", index=False)
val_df.to_csv(output_dir / "val.csv", index=False)
test_df.to_csv(output_dir / "test.csv", index=False)

json.dump({
    "method": "(Pre-)Training-Validation-Testing",
    "input": str(input_path),
    "rows_total": len(df),
    "rows_pretrain": len(pretrain_df),
    "rows_train": len(train_df),
    "rows_val": len(val_df),
    "rows_test": len(test_df),
    "ratios": {"pretrain": args.pretrain_size, "train": args.train_size, "val": args.val_size, "test": args.test_size},
    "seed": args.seed,
    "target": args.target,
    "stratified": stratify_col is not None
}, open(output_dir / "summary.json", "w"), indent=2, ensure_ascii=False)
print(f"[OK] Saved to: {output_dir}")
