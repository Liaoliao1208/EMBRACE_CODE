# -*- coding: utf-8 -*-
"""
missing_data_management.py
仅负责 Missing Data Management：
- 读入 DATA.xlsx / .csv（可用 --input 指定）
- 先按缺失比例阈值删除列/行
- 对数值列按 mean/median/zero 填充
- 对非数值列按 mode/constant/ffill/bfill 填充
- 输出 enrichment/missing_data_management.xlsx
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def load_df(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    elif suffix in [".csv", ".tsv"]:
        sep = "," if suffix == ".csv" else "\t"
        return pd.read_csv(path, sep=sep)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

def save_xlsx(df: pd.DataFrame, path: str):
    ensure_dir(Path(path).parent)
    df.to_excel(path, index=False)

def infer_numeric_cols(df: pd.DataFrame):
    return df.select_dtypes(include=[np.number]).columns.tolist()

def main():
    parser = argparse.ArgumentParser(description="Missing Data Management (独立脚本)")
    parser.add_argument("--input", default="DATA.xlsx", help="输入数据路径 (.xlsx/.csv)")
    parser.add_argument("--col-thresh", type=float, default=1.0, help="保留列的非缺失比例阈值 (0~1]，低于则删除列；默认1.0不删")
    parser.add_argument("--row-thresh", type=float, default=0.0, help="保留行的非缺失比例阈值 (0~1]，低于则删除行；默认0.0不删")
    parser.add_argument("--num-fill", choices=["mean","median","zero"], default="mean", help="数值列填充方式")
    parser.add_argument("--cat-fill", choices=["mode","constant","ffill","bfill"], default="mode", help="非数值列填充方式")
    parser.add_argument("--cat-constant", default="NA", help="cat-fill=constant 时使用的常量")
    parser.add_argument("--output-dir", default="enrichment", help="输出目录，固定为 enrichment 也可覆盖")
    args = parser.parse_args()

    df = load_df(args.input)

    # 删除列（按非缺失比例）
    if 0 < args.col_thresh <= 1:
        keep_cols = [c for c in df.columns if df[c].notna().mean() >= args.col_thresh]
        df = df[keep_cols]

    # 删除行（按非缺失比例）
    if 0 < args.row_thresh <= 1:
        df = df[df.notna().mean(axis=1) >= args.row_thresh]

    num_cols = infer_numeric_cols(df)
    cat_cols = [c for c in df.columns if c not in num_cols]

    # 数值列填充
    if num_cols:
        if args.num_fill == "mean":
            fill_vals = df[num_cols].mean(numeric_only=True)
        elif args.num_fill == "median":
            fill_vals = df[num_cols].median(numeric_only=True)
        else:
            fill_vals = {c: 0 for c in num_cols}
        df[num_cols] = df[num_cols].fillna(fill_vals)

    # 非数值列填充
    if cat_cols:
        if args.cat_fill == "mode":
            mode_vals = {}
            for c in cat_cols:
                m = df[c].mode(dropna=True)
                mode_vals[c] = m.iloc[0] if not m.empty else args.cat_constant
            df[cat_cols] = df[cat_cols].fillna(mode_vals)
        elif args.cat_fill == "constant":
            df[cat_cols] = df[cat_cols].fillna(args.cat_constant)
        elif args.cat_fill == "ffill":
            df[cat_cols] = df[cat_cols].ffill()
        elif args.cat_fill == "bfill":
            df[cat_cols] = df[cat_cols].bfill()

    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)
    out_path = out_dir / "missing_data_management.xlsx"
    save_xlsx(df, str(out_path))
    print(f"[OK] Saved: {out_path.resolve()}")

if __name__ == "__main__":
    main()
