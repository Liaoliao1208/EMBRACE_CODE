# -*- coding: utf-8 -*-
"""
04_categorical_feature_transformation.py
- 去空白、统一大小写
- 常见空值字符串 -> NaN
- 稀有类别按频次阈值合并为 'OTHER'（--min-count）
"""
import argparse, re
from pathlib import Path
import numpy as np
import pandas as pd

OUTDIR = Path("FeatureEngineering")
OUTNAME = "04_categorical_feature_transformation.xlsx"
COMMON_NA = {"", "na", "n/a", "none", "null", "nan"}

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

def clean_str(x):
    if pd.isna(x): return np.nan
    s = str(x).strip()
    s_low = s.lower()
    return np.nan if s_low in COMMON_NA else s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="DATA.xlsx")
    ap.add_argument("--min-count", type=int, default=10, help="小于该频次的类别合并为 OTHER")
    args = ap.parse_args()

    df = safe_read(args.input)
    obj_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    for c in obj_cols:
        df[c] = df[c].map(clean_str)
        # 统一到小写便于合并，但保留原值可选
        df[c] = df[c].str.lower()

        vc = df[c].value_counts(dropna=True)
        rare = set(vc[vc < args.min_count].index)
        df[c] = df[c].apply(lambda v: ("other" if (isinstance(v, str) and v in rare) else v))

    ensure_dir(OUTDIR)
    df.to_excel(OUTDIR / OUTNAME, index=False)
    print(f"[OK] 已保存：{OUTDIR / OUTNAME}")

if __name__ == "__main__":
    main()
