# -*- coding: utf-8 -*-
"""
02_feature_importance_analysis.py
使用随机森林评估特征重要性（分类/回归自动判别）。
输出：
- FeatureEngineering/02_feature_importance_analysis.xlsx（重要性表）
- FeatureEngineering/02_feature_importance_analysis.png（条形图，可选）
"""
import argparse, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.utils.multiclass import type_of_target
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

OUTDIR = Path("FeatureEngineering")
BASENAME = "02_feature_importance_analysis"
XLSX = BASENAME + ".xlsx"
PNG = BASENAME + ".png"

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
    ap.add_argument("--n_estimators", type=int, default=300)
    ap.add_argument("--max_depth", type=int, default=None)
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--plot", action="store_true", help="保存条形图")
    args = ap.parse_args()

    df = safe_read(args.input)
    if args.target not in df.columns:
        raise ValueError(f"未找到目标列：{args.target}")
    y = df[args.target]
    X = df.drop(columns=[args.target])

    # 仅保留数值特征
    X = X.select_dtypes(include=[np.number]).copy()
    if X.shape[1] == 0:
        raise ValueError("没有数值特征可用于重要性计算。")

    y_type = type_of_target(y)
    is_classification = y_type in ["binary", "multiclass", "multiclass-ovo", "multiclass-ovr"]

    model = (RandomForestClassifier if is_classification else RandomForestRegressor)(
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        random_state=args.random_state, n_jobs=-1
    )
    model.fit(X, y)

    importances = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    ensure_dir(OUTDIR)
    out_xlsx = OUTDIR / XLSX
    importances.to_excel(out_xlsx, index=False)

    if args.plot:
        plt.figure(figsize=(8, max(4, 0.25*len(importances))))
        importances.set_index("feature")["importance"].iloc[::-1].plot(kind="barh")
        plt.tight_layout()
        plt.savefig(OUTDIR / PNG, dpi=200)
        plt.close()

    print(f"[OK] 已保存：{out_xlsx}" + (f"；图：{OUTDIR/PNG}" if args.plot else ""))

if __name__ == "__main__":
    main()
