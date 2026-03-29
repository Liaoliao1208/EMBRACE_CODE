# -*- coding: utf-8 -*-
"""
3_Assess_Probabilistic_Predictions.py
二分类：校准曲线、Brier分数、对数损失、ROC；多分类：macro Brier 与 log loss
回归数据将提示“不适用”并保存说明文件
"""
import argparse, warnings
from pathlib import Path
from typing import Optional
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, RocCurveDisplay
from sklearn.preprocessing import label_binarize
from sklearn.calibration import calibration_curve

warnings.filterwarnings("ignore")

def ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)

def load_xy(path: str, sheet: Optional[str], target: Optional[str]):
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path, sheet_name=sheet) if sheet else pd.read_excel(path)
    if target and target in df.columns:
        y = df[target]; X = df.drop(columns=[target])
    else:
        y = df.iloc[:, -1]; X = df.iloc[:, :-1]
    return X, y

def is_classification(y: pd.Series):
    if pd.api.types.is_integer_dtype(y) or pd.api.types.is_bool_dtype(y) or y.nunique()<=20:
        return True
    return pd.api.types.is_object_dtype(y) or pd.api.types.is_categorical_dtype(y)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="DATA.xlsx")
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--target", default="y")
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_root", default="Data Splitting")
    args = ap.parse_args()

    X, y = load_xy(args.input, args.sheet, args.target if args.target else None)
    folder = Path(args.output_root) / Path(__file__).stem
    ensure_dir(folder)

    if not is_classification(y):
        (folder / "README.txt").write_text("该脚本用于分类概率评估；当前数据推断为回归，不适用。")
        print("Detected regression target. Wrote note. Done.")
        return

    if not pd.api.types.is_numeric_dtype(y):
        y = y.astype("category").cat.codes
    classes = np.unique(y)
    n_classes = len(classes)

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, random_state=args.seed))
    model.fit(Xtr, ytr)
    proba = model.predict_proba(Xte)

    results = {}
    if n_classes == 2:
        p1 = proba[:, 1]
        results["brier"] = float(brier_score_loss(yte, p1))
        results["logloss"] = float(log_loss(yte, proba))
        try:
            results["roc_auc"] = float(roc_auc_score(yte, p1))
        except Exception:
            results["roc_auc"] = float("nan")

        frac_pos, mean_pred = calibration_curve(yte, p1, n_bins=10)
        plt.figure()
        plt.plot(mean_pred, frac_pos, marker="o", label="Calibration")
        plt.plot([0, 1], [0, 1], "--", label="Perfect")
        plt.xlabel("Mean predicted probability"); plt.ylabel("Fraction of positives")
        plt.legend(); plt.title("Reliability Diagram (Binary)")
        plt.tight_layout()
        plt.savefig(folder / f"{Path(__file__).stem}_calibration.png", dpi=300)

        plt.figure()
        RocCurveDisplay.from_predictions(yte, p1)
        plt.title("ROC Curve")
        plt.tight_layout()
        plt.savefig(folder / f"{Path(__file__).stem}_roc.png", dpi=300)

    else:
        y_bin = label_binarize(yte, classes=classes)
        briers = [brier_score_loss(y_bin[:, i], proba[:, i]) for i in range(n_classes)]
        results["brier_macro"] = float(np.mean(briers))
        results["logloss"] = float(log_loss(yte, proba))
        (folder / "NOTE.txt").write_text("多分类暂未绘制校准/ROC图；已计算macro Brier与log loss。")

    pd.Series(results).to_csv(folder / f"{Path(__file__).stem}_metrics.csv")
    print("Saved to:", folder)

if __name__ == "__main__":
    main()
