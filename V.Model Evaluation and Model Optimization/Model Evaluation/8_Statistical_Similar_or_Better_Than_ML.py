# -*- coding: utf-8 -*-
"""
8_Statistical_Similar_or_Better_Than_ML.py
=========================================================
功能（中文）：
    检查统计模型在性能上是否与机器学习模型相当或更优。

Function (English):
    Evaluate whether the statistical model performs similar or better than ML model.
"""
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import r2_score, accuracy_score

SCRIPT_NAME = "8_Statistical_Similar_or_Better_Than_ML"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "Data_Evaluation_Templates" / "DATA_compare.xlsx"
OUT_DIR = Path("Data Splitting") / SCRIPT_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)

def infer_task(y_true):
    return "classification" if y_true.nunique() <= max(20, int(0.05 * len(y_true))) else "regression"

def compare_similarity(df):
    y_true, ml_pred, stat_pred = [pd.to_numeric(df.iloc[:, i], errors="coerce").dropna() for i in range(3)]
    task = infer_task(y_true)
    result = {"task": task}

    if task == "regression":
        r2_ml, r2_stat = r2_score(y_true, ml_pred), r2_score(y_true, stat_pred)
        result.update({"R2_ML": r2_ml, "R2_Stat": r2_stat,
                       "Stat_Similar_or_Better": abs(r2_ml - r2_stat) < 0.05 or r2_stat > r2_ml})
    else:
        ml_pred, stat_pred = (ml_pred >= 0.5).astype(int), (stat_pred >= 0.5).astype(int)
        y_true = y_true.astype(int)
        acc_ml, acc_stat = accuracy_score(y_true, ml_pred), accuracy_score(y_true, stat_pred)
        result.update({"ACC_ML": acc_ml, "ACC_Stat": acc_stat,
                       "Stat_Similar_or_Better": abs(acc_ml - acc_stat) < 0.03 or acc_stat > acc_ml})
    return pd.DataFrame([result])

def main():
    parser = argparse.ArgumentParser(description="Check if statistical model performs similar or better than ML model.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    args = parser.parse_args()
    df = pd.read_excel(args.input)
    result = compare_similarity(df)

    out_xlsx = OUT_DIR / f"{SCRIPT_NAME}.xlsx"
    out_txt = OUT_DIR / f"{SCRIPT_NAME}_summary.txt"
    result.to_excel(out_xlsx, index=False)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(result.to_string(index=False))
    print(f"✅ {SCRIPT_NAME} 完成，结果保存至：{out_xlsx.resolve()}")

if __name__ == "__main__":
    main()
