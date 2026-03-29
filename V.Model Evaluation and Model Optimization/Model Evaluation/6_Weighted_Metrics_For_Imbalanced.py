# -*- coding: utf-8 -*-
"""
6_Weighted_Metrics_For_Imbalanced.py
=========================================================
功能（中文）：
    针对类别不平衡（Imbalanced）数据计算加权指标。
    仅适用于分类任务。

Function (English):
    Compute weighted classification metrics for imbalanced datasets.
    Only applies to classification tasks.
"""
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, roc_auc_score

SCRIPT_NAME = "6_Weighted_Metrics_For_Imbalanced"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "Data_Evaluation_Templates" / "DATA_imbalanced.xlsx"
OUT_DIR = Path("Data Splitting") / SCRIPT_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)

def compute_weighted(df):
    y_true, y_pred = pd.to_numeric(df.iloc[:, 0], errors="coerce"), pd.to_numeric(df.iloc[:, -1], errors="coerce")
    y_true, y_pred = y_true.dropna().astype(int), y_pred.dropna()
    if np.issubdtype(y_pred.dtype, np.floating):
        print("⚠️ 检测到连续预测值，按阈值0.5自动转换为离散标签。")
        y_pred = (y_pred >= 0.5).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "F1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "Balanced_ACC": balanced_accuracy_score(y_true, y_pred)
    }
    if "y_prob" in df.columns:
        try:
            metrics["AUC"] = roc_auc_score(y_true, df["y_prob"])
        except Exception as e:
            print(f"AUC计算失败：{e}")
    return pd.DataFrame([metrics])

def main():
    parser = argparse.ArgumentParser(description="Compute weighted metrics for imbalanced data.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    args = parser.parse_args()
    df = pd.read_excel(args.input)
    result = compute_weighted(df)

    out_xlsx = OUT_DIR / f"{SCRIPT_NAME}.xlsx"
    out_txt = OUT_DIR / f"{SCRIPT_NAME}_summary.txt"
    result.to_excel(out_xlsx, index=False)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(result.to_string(index=False))
    print(f"✅ {SCRIPT_NAME} 完成，结果保存至：{out_xlsx.resolve()}")

if __name__ == "__main__":
    main()
