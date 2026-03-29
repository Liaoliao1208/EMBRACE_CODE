# -*- coding: utf-8 -*-
"""
01_initial_variable_exclusion.py
按列名排除变量：--drop "col1,col2" 或 --drop-file path.txt(每行一个列名)
默认输入 DATA.xlsx，输出 FeatureEngineering/01_initial_variable_exclusion.xlsx
"""
import argparse, os, sys, json
from pathlib import Path
import pandas as pd

OUTDIR = Path("FeatureEngineering")
OUTNAME = "01_initial_variable_exclusion.xlsx"

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def safe_read(path: str) -> pd.DataFrame:
    ext = Path(path).suffix.lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported input format: {ext}")

def load_drop_list(drop: str, drop_file: str):
    cols = []
    if drop:
        cols += [c.strip() for c in drop.split(",") if c.strip()]
    if drop_file:
        with open(drop_file, "r", encoding="utf-8") as f:
            cols += [ln.strip() for ln in f if ln.strip()]
    return list(dict.fromkeys(cols))  # 去重保序

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="DATA.xlsx", help="输入数据文件（xlsx/csv/parquet）")
    ap.add_argument("--drop", default="", help='逗号分隔列名，如 "A,B,C"')
    ap.add_argument("--drop-file", default="", help="列名清单文件：每行一个列名")
    args = ap.parse_args()

    df = safe_read(args.input)
    drop_cols = load_drop_list(args.drop, args.drop_file)
    keep_missing = [c for c in drop_cols if c not in df.columns]
    if keep_missing:
        print(f"[WARN] 下列列名在数据中不存在，忽略：{keep_missing}")

    df2 = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    ensure_dir(OUTDIR)
    outpath = OUTDIR / OUTNAME
    df2.to_excel(outpath, index=False)
    print(f"[OK] 已保存：{outpath}")

if __name__ == "__main__":
    main()
