# -*- coding: utf-8 -*-
"""
3_Studied_Underfitting_Issue.py
=========================================================
功能（中文）：
    检测模型是否存在欠拟合（Underfitting）问题。
    自动识别任务类型并比较训练与测试集性能差异。

Function (English):
    Detect underfitting by comparing train and test performance.
    Supports both regression and classification.
"""
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import r2_score, accuracy_score

SCRIPT_NAME = "3_Studied_Underfitting_Issue"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "Data_Evaluation_Templates" / "DATA_train_test.xlsx"
OUT_DIR = Path("Data Splitting") / SCRIPT_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)


def infer_task(y_true):
    return "classification" if y_true.nunique() <= max(20, int(0.05 * len(y_true))) else "regression"


def check_underfitting(df):
    ytr, ptr, yte, pte = [pd.to_numeric(df.iloc[:, i], errors="coerce").dropna() for i in range(4)]
    task = infer_task(ytr)
    metrics = {"task": task}

    if task == "regression":
        r2_train, r2_test = r2_score(ytr, ptr), r2_score(yte, pte)
        metrics.update({"R2_train": r2_train, "R2_test": r2_test,
                        "Underfitting": r2_train < 0.5 and abs(r2_train - r2_test) < 0.1})
    else:
        ptr, pte = (ptr >= 0.5).astype(int), (pte >= 0.5).astype(int)
        ytr, yte = ytr.astype(int), yte.astype(int)
        acc_train, acc_test = accuracy_score(ytr, ptr), accuracy_score(yte, pte)
        metrics.update({"ACC_train": acc_train, "ACC_test": acc_test,
                        "Underfitting": acc_train < 0.7 and abs(acc_train - acc_test) < 0.05})
    return pd.DataFrame([metrics])


def main():
    parser = argparse.ArgumentParser(description="Check underfitting issue automatically.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    args = parser.parse_args()
    df = pd.read_excel(args.input)
    result = check_underfitting(df)

    out_xlsx = OUT_DIR / f"{SCRIPT_NAME}.xlsx"
    out_txt = OUT_DIR / f"{SCRIPT_NAME}_summary.txt"
    result.to_excel(out_xlsx, index=False)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(result.to_string(index=False))
    print(f"✅ {SCRIPT_NAME} 完成，结果保存至：{out_xlsx.resolve()}")


if __name__ == "__main__":
    main()
