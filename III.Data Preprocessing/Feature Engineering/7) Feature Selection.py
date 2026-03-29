# -*- coding: utf-8 -*-
"""
07_feature_selection.py
数值特征上执行：
- 方差阈值过滤（--var-threshold）
- 互信息（回归/分类自动判别）或 ANOVA F，选 Top-K（--k）
输出：
- 选中特征后的数据表
- 被选中特征列表（xlsx）
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.feature_selection import VarianceThreshold, mutual_info_regression, mutual_info_classif, f_classif, f_regression
from sklearn.utils.multiclass import type_of_target

OUTDIR = Path("FeatureEngineering")
BASENAME = "07_feature_selection"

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
    ap.add_argument("--var-threshold", type=float, default=0.0)
    ap.add_argument("--k", type=int, default=20, help="互信息/ANOVA 选择 Top-K 数量")
    args = ap.parse_args()

    df = safe_read(args.input)
    if args.target not in df.columns:
        raise ValueError(f"未找到目标列：{args.target}")
    y = df[args.target]
    X = df.drop(columns=[args.target])

    X = X.select_dtypes(include=[np.number]).copy()
    if X.shape[1] == 0:
        raise ValueError("没有数值特征可用于选择。")

    # 方差阈值
    vt = VarianceThreshold(threshold=args.var_threshold)
    X_vt = vt.fit_transform(X)
    cols_vt = X.columns[vt.get_support(indices=True)]

    X2 = pd.DataFrame(X_vt, columns=cols_vt)

    # 互信息/ANOVA
    y_type = type_of_target(y)
    is_clf = y_type in ["binary","multiclass","multiclass-ovo","multiclass-ovr"]

    if is_clf:
        scores = mutual_info_classif(X2, y, random_state=42)
    else:
        scores = mutual_info_regression(X2, y, random_state=42)

    sc = pd.DataFrame({"feature": X2.columns, "score": scores}).sort_values("score", ascending=False)
    top = sc.head(min(args.k, len(sc)))["feature"].tolist()

    out_df = pd.concat([X2[top], y.reset_index(drop=True)], axis=1)

    ensure_dir(OUTDIR)
    out_df.to_excel(OUTDIR / f"{BASENAME}.xlsx", index=False)
    sc.to_excel(OUTDIR / f"{BASENAME}_scores.xlsx", index=False)
    print(f"[OK] 选中 {len(top)} 特征；已保存：{OUTDIR / (BASENAME+'.xlsx')}")

if __name__ == "__main__":
    main()
