# -*- coding: utf-8 -*-
"""
09_feature_scaling_Y.py
仅对目标列进行缩放（标准化/最小最大/对数等）
--method: standard|minmax|log1p|none
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

OUTDIR = Path("FeatureEngineering")
OUTNAME = "09_feature_scaling_Y.xlsx"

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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="DATA.xlsx")
    ap.add_argument("--target", default="Target")
    ap.add_argument("--method", default="standard")
    args = ap.parse_args()

    df = safe_read(args.input)
    if args.target not in df.columns:
        raise ValueError(f"未找到目标列：{args.target}")

    y = df[args.target].astype(float)
    if args.method == "standard":
        scaler = StandardScaler()
        df[args.target + "_scaled"] = scaler.fit_transform(y.values.reshape(-1,1))
    elif args.method == "minmax":
        scaler = MinMaxScaler()
        df[args.target + "_scaled"] = scaler.fit_transform(y.values.reshape(-1,1))
    elif args.method == "log1p":
        df[args.target + "_scaled"] = np.log1p(y.clip(lower=0))
    elif args.method == "none":
        df[args.target + "_scaled"] = y
    else:
        raise ValueError("method 必须为 standard|minmax|log1p|none")

    ensure_dir(OUTDIR)
    df.to_excel(OUTDIR / OUTNAME, index=False)
    print(f"[OK] 已保存：{OUTDIR / OUTNAME}")

if __name__ == "__main__":
    main()
