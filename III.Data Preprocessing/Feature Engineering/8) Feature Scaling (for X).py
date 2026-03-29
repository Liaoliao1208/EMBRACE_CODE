# -*- coding: utf-8 -*-
"""
08_feature_scaling_X.py
对 X（除去 Target）执行缩放：
--method: standard|minmax|robust|none
输出：缩放后的数据表
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

OUTDIR = Path("FeatureEngineering")
OUTNAME = "08_feature_scaling_X.xlsx"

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

def get_scaler(method: str):
    if method == "standard": return StandardScaler()
    if method == "minmax": return MinMaxScaler()
    if method == "robust": return RobustScaler()
    if method == "none": return None
    raise ValueError("method 必须为 standard|minmax|robust|none")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="DATA.xlsx")
    ap.add_argument("--target", default="Target")
    ap.add_argument("--method", default="standard")
    args = ap.parse_args()

    df = safe_read(args.input)
    y = df[args.target] if args.target in df.columns else None
    X = df.drop(columns=[args.target]) if y is not None else df

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    X2 = X.copy()
    scaler = get_scaler(args.method)
    if scaler and num_cols:
        X2[num_cols] = scaler.fit_transform(X[num_cols])

    out_df = pd.concat([X2, y], axis=1) if y is not None else X2

    ensure_dir(OUTDIR)
    out_df.to_excel(OUTDIR / OUTNAME, index=False)
    print(f"[OK] 已保存：{OUTDIR / OUTNAME}")

if __name__ == "__main__":
    main()
