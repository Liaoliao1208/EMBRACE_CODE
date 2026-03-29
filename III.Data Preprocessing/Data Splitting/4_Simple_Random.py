# -*- coding: utf-8 -*-
"""
4_Simple_Random.py
简单随机抽样；输出 sample.csv / remainder.csv 到 Data Splitting/4_Simple_Random/
"""
import argparse, json
from pathlib import Path
import pandas as pd

# ---------------- 通用路径控制 ----------------
BASE_DIR = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description="Simple Random Sampling")
ap.add_argument("--input", default="DATA.xlsx")
ap.add_argument("--sample_frac", type=float, default=0.2)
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

df = read_table(input_path).sample(frac=1.0, random_state=args.seed)  # 固定随机性
sample_df = df.sample(frac=args.sample_frac, random_state=args.seed)
remainder_df = df.drop(sample_df.index)

sample_df.to_csv(output_dir / "sample.csv", index=False)
remainder_df.to_csv(output_dir / "remainder.csv", index=False)

json.dump({
    "method": "Simple Random",
    "input": str(input_path),
    "rows_total": len(df),
    "rows_sample": len(sample_df),
    "rows_remainder": len(remainder_df),
    "sample_frac": args.sample_frac,
    "seed": args.seed
}, open(output_dir / "summary.json", "w"), indent=2, ensure_ascii=False)
print(f"[OK] Saved to: {output_dir}")
