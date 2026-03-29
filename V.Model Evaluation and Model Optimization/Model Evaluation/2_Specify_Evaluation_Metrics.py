# -*- coding: utf-8 -*-
"""
2_Specify_Evaluation_Metrics.py
=========================================================
功能（中文）：
    自动识别任务类型并计算相应评估指标。
    回归任务：R²、RMSE、MAE；
    分类任务：Accuracy、F1、Balanced ACC、AUC（若有 y_prob）。

Function (English):
    Automatically detect task type and compute evaluation metrics.
    Regression: R², RMSE, MAE;
    Classification: Accuracy, F1, Balanced ACC, AUC (if available).
"""
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, f1_score, roc_auc_score, balanced_accuracy_score
)

SCRIPT_NAME = "2_Specify_Evaluation_Metrics"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "Data_Evaluation_Templates" / "DATA.xlsx"
OUT_DIR = Path("Data Splitting") / SCRIPT_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)


def infer_task(y_true):
    return "classification" if y_true.nunique() <= max(20, int(0.05 * len(y_true))) else "regression"


def compute_metrics(df):
    y_true, y_pred = df.iloc[:, 0].copy(), df.iloc[:, -1].copy()
    y_true = pd.to_numeric(y_true, errors="coerce").dropna()
    y_pred = pd.to_numeric(y_pred, errors="coerce").dropna()

    task = infer_task(y_true)
    metrics = {"task": task}

    if task == "regression":
        metrics.update({
            "R2": r2_score(y_true, y_pred),
            "RMSE": mean_squared_error(y_true, y_pred, squared=False),
            "MAE": mean_absolute_error(y_true, y_pred)
        })
    else:
        if np.issubdtype(y_pred.dtype, np.floating) and (len(np.unique(y_pred)) > 2 or y_pred.max() > 1):
            print("⚠️ 检测到连续预测值，按阈值0.5自动转为离散标签。")
            y_pred = (y_pred >= 0.5).astype(int)
        y_true, y_pred = y_true.astype(int), y_pred.astype(int)
        metrics.update({
            "Accuracy": accuracy_score(y_true, y_pred),
            "F1_weighted": f1_score(y_true, y_pred, average="weighted"),
            "Balanced_ACC": balanced_accuracy_score(y_true, y_pred)
        })
        if "y_prob" in df.columns:
            try:
                metrics["AUC"] = roc_auc_score(y_true, df["y_prob"])
            except Exception as e:
                print(f"AUC计算失败：{e}")

    return pd.DataFrame([metrics])


def main():
    parser = argparse.ArgumentParser(description="Automatically compute model metrics.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    args = parser.parse_args()

    df = pd.read_excel(args.input)
    result = compute_metrics(df)

    out_xlsx = OUT_DIR / f"{SCRIPT_NAME}.xlsx"
    out_txt = OUT_DIR / f"{SCRIPT_NAME}_summary.txt"
    result.to_excel(out_xlsx, index=False)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(result.to_string(index=False))
    print(f"✅ {SCRIPT_NAME} 完成，结果保存至：{out_xlsx.resolve()}")


if __name__ == "__main__":
    main()
