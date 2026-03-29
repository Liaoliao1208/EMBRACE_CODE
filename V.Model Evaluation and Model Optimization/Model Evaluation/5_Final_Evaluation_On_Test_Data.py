# -*- coding: utf-8 -*-
"""
5_Final_Evaluation_On_Test_Data.py
=========================================================
功能（中文）：
    对最终测试集进行模型性能评估。
    自动识别任务类型，输出回归/分类对应指标。

Function (English):
    Perform final model evaluation on the test dataset.
    Automatically detects task type and computes relevant metrics.
"""
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, f1_score, balanced_accuracy_score
)

SCRIPT_NAME = "5_Final_Evaluation_On_Test_Data"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "Data_Evaluation_Templates" / "DATA_train_test.xlsx"
OUT_DIR = Path("Data Splitting") / SCRIPT_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)

def infer_task(y_true):
    return "classification" if y_true.nunique() <= max(20, int(0.05 * len(y_true))) else "regression"

def evaluate_test(df):
    y_true, y_pred = pd.to_numeric(df.iloc[:, 2], errors="coerce").dropna(), pd.to_numeric(df.iloc[:, 3], errors="coerce").dropna()
    task = infer_task(y_true)
    result = {"task": task}

    if task == "regression":
        result.update({
            "R2": r2_score(y_true, y_pred),
            "RMSE": mean_squared_error(y_true, y_pred, squared=False),
            "MAE": mean_absolute_error(y_true, y_pred)
        })
    else:
        if np.issubdtype(y_pred.dtype, np.floating) and len(np.unique(y_pred)) > 2:
            print("⚠️ 检测到连续预测值，按阈值0.5自动转换为离散标签。")
            y_pred = (y_pred >= 0.5).astype(int)
        y_true, y_pred = y_true.astype(int), y_pred.astype(int)
        result.update({
            "Accuracy": accuracy_score(y_true, y_pred),
            "F1_weighted": f1_score(y_true, y_pred, average="weighted"),
            "Balanced_ACC": balanced_accuracy_score(y_true, y_pred)
        })
    return pd.DataFrame([result])

def main():
    parser = argparse.ArgumentParser(description="Final model evaluation on test data.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    args = parser.parse_args()
    df = pd.read_excel(args.input)
    result = evaluate_test(df)

    out_xlsx = OUT_DIR / f"{SCRIPT_NAME}.xlsx"
    out_txt = OUT_DIR / f"{SCRIPT_NAME}_summary.txt"
    result.to_excel(out_xlsx, index=False)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(result.to_string(index=False))
    print(f"✅ {SCRIPT_NAME} 完成，结果保存至：{out_xlsx.resolve()}")

if __name__ == "__main__":
    main()
