# -*- coding: utf-8 -*-
"""
05_dummy_feature_removal.py
自动从独热编码组中移除一个基列（按组的首个类别）。
组启发式：按最后一个下划线 '_' 之前的前缀归组，如 city_beijing, city_shanghai -> 组 'city'
同时检查每组列是否都是 {0,1}。
"""
import argparse, re
from pathlib import Path
import numpy as np
import pandas as pd

OUTDIR = Path("FeatureEngineering")
OUTNAME = "05_dummy_feature_removal.xlsx"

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

def group_by_prefix(cols):
    groups = {}
    for c in cols:
        if "_" in c:
            pref = c.rsplit("_", 1)[0]
            groups.setdefault(pref, []).append(c)
    return {k: sorted(v) for k, v in groups.items() if len(v) >= 2}

def is_dummy_col(series: pd.Series) -> bool:
    vals = series.dropna().unique()
    return set(vals).issubset({0, 1})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="DATA.xlsx")
    ap.add_argument("--protect", default="", help="逗号分隔，不从这些组移除基列")
    args = ap.parse_args()

    df = safe_read(args.input)
    groups = group_by_prefix(df.columns)
    protect = {g.strip() for g in args.protect.split(",") if g.strip()}

    drop_cols = []
    for g, cols in groups.items():
        if g in protect:
            continue
        is_dummy_group = all(is_dummy_col(df[c]) for c in cols)
        if is_dummy_group:
            base = cols[0]  # 按排序后的首列作为基列
            drop_cols.append(base)

    df2 = df.drop(columns=drop_cols, errors="ignore")

    ensure_dir(OUTDIR)
    df2.to_excel(OUTDIR / OUTNAME, index=False)

    if drop_cols:
        print(f"[OK] 已移除基列 {len(drop_cols)} 个：{drop_cols[:10]}{'...' if len(drop_cols)>10 else ''}")
    else:
        print("[OK] 未发现需要移除的虚拟变量基列。")
    print(f"[OK] 已保存：{OUTDIR / OUTNAME}")

if __name__ == "__main__":
    main()
