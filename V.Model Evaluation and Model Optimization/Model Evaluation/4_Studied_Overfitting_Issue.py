# -*- coding: utf-8 -*-
"""
4_Studied_Overfitting_Issue.py
=========================================================
功能（中文）：
    检测模型是否存在过拟合（Overfitting）问题。
    自动识别任务类型并比较训练与测试集性能差异。

Function (English):
    Detect overfitting by comparing train and test performance.
    Supports both regression and classification.
"""
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import r2_score, accuracy_score

SCRIPT_NAME = "4_Studied_Overfitting_Issue"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "Data_Evaluation_Templates" / "DATA_train_test.xlsx"
OUT_DIR = Path("Data Splitting") / SCRIPT_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)

def infer_task(y_true):
    return "classification" if y_true.nunique() <= max(20, int(0.05 * len(y_true))) else "regression"

def check_overfitting(df):
    ytr, ptr, yte, pte = [pd.to_numeric(df.iloc[:, i], errors="coerce").dropna() for i in range(4)]
    task = infer_task(ytr)
    metrics = {"task": task}

    if task == "regression":
        r2_train, r2_test = r2_score(ytr, ptr), r2_score(yte, pte)
        diff = r2_train - r2_test
        metrics.update({"R2_train": r2_train, "R2_test": r2_test,
                        "Overfitting": diff > 0.15})
    else:
        ptr, pte = (ptr >= 0.5).astype(int), (pte >= 0.5).astype(int)
        ytr, yte = ytr.astype(int), yte.astype(int)
        acc_train, acc_test = accuracy_score(ytr, ptr), accuracy_score(yte, pte)
        diff = acc_train - acc_test
        metrics.update({"ACC_train": acc_train, "ACC_test": acc_test,
                        "Overfitting": diff > 0.1})
    return pd.DataFrame([metrics])

def main():
    parser = argparse.ArgumentParser(description="Check overfitting issue automatically.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    args = parser.parse_args()
    df = pd.read_excel(args.input)
    result = check_overfitting(df)

    out_xlsx = OUT_DIR / f"{SCRIPT_NAME}.xlsx"
    out_txt = OUT_DIR / f"{SCRIPT_NAME}_summary.txt"
    result.to_excel(out_xlsx, index=False)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(result.to_string(index=False))
    print(f"✅ {SCRIPT_NAME} 完成，结果保存至：{out_xlsx.resolve()}")

if __name__ == "__main__":
    main()
