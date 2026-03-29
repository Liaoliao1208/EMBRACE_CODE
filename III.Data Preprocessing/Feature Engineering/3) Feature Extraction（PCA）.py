# -*- coding: utf-8 -*-
"""
03_feature_extraction_pca.py
对数值特征执行 PCA（Y 不参与），保留 n_components 或 解释率阈值。
输出：
- FeatureEngineering/03_feature_extraction_pca.xlsx（PCA 得分）
- FeatureEngineering/03_feature_extraction_pca_meta.xlsx（方差解释率等）
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

OUTDIR = Path("FeatureEngineering")
BASENAME = "03_feature_extraction_pca"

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
    ap.add_argument("--n_components", type=float, default=0.95,
                    help="整数=主成分数；(0,1]=累计解释率阈值")
    args = ap.parse_args()

    df = safe_read(args.input)
    if args.target in df.columns:
        X = df.drop(columns=[args.target])
        y = df[[args.target]]
    else:
        X, y = df, None

    X = X.select_dtypes(include=[np.number]).copy()
    if X.shape[1] == 0:
        raise ValueError("没有数值特征可进行 PCA。")

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    pca = PCA(n_components=args.n_components)
    Z = pca.fit_transform(Xs)

    pcs = pd.DataFrame(Z, columns=[f"PC{i+1}" for i in range(Z.shape[1])])
    if y is not None:
        pcs = pd.concat([pcs, y.reset_index(drop=True)], axis=1)

    meta = pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(len(pca.explained_variance_ratio_))],
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_ratio": np.cumsum(pca.explained_variance_ratio_)
    })

    ensure_dir(OUTDIR)
    pcs.to_excel(OUTDIR / f"{BASENAME}.xlsx", index=False)
    meta.to_excel(OUTDIR / f"{BASENAME}_meta.xlsx", index=False)
    print(f"[OK] 已保存：{OUTDIR / (BASENAME+'.xlsx')} 及 {OUTDIR / (BASENAME+'_meta.xlsx')}")

if __name__ == "__main__":
    main()
