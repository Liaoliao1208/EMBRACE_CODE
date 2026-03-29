# -*- coding: utf-8 -*-
"""
MS3_Family_Others.py
Only: ML Family = Others
- 读取 DATA.xlsx 并推断任务类型
- 推荐非树非神经网络的常用方法（含统计学习方法）
- 输出到 Data Splitting/MS3_Family_Others.xlsx
"""

import argparse
import json
from pathlib import Path
import pandas as pd

DEFAULT_INPUT = "DATA.xlsx"
OUTPUT_DIR = Path("Data Splitting")

OTHER_METHODS = [
    # name, shallow/deep, is_statistical
    ("LinearRegression / LogisticRegression", "Shallow ML", 1),
    ("Ridge / Lasso / ElasticNet", "Shallow ML", 1),
    ("SVM (SVC/SVR)", "Shallow ML", 0),
    ("kNN (Classifier/Regressor)", "Shallow ML", 0),
    ("NaiveBayes", "Shallow ML", 1),
    ("GaussianProcess (GPR/GPC)", "Shallow ML", 1),
]

def infer_task_type(y: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(y):
        if y.nunique(dropna=True) <= 20:
            return "classification"
        return "regression"
    return "classification"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--target", default=None)
    args = parser.parse_args()

    df = pd.read_excel(args.input)
    target = args.target or df.columns[-1]
    y = df[target]
    task = infer_task_type(y)

    rows = []
    for name, ml_type, is_stat in OTHER_METHODS:
        rows.append({
            "method_name": name,
            "family": "Others",
            "type": ml_type,
            "task_supported": "both",
            "is_statistical": int(is_stat),
            "reason": f"{name} 为{'统计学习' if is_stat else '机器学习'}代表方法，适用于{task}（按相应变体选择）。"
        })

    out_df = pd.DataFrame(rows)
    N = int((out_df["is_statistical"] == 0).sum())
    M = int((out_df["is_statistical"] == 1).sum())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "MS3_Family_Others.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as w:
        out_df.to_excel(w, index=False, sheet_name="candidates")
        pd.DataFrame([{"N(ML)": N, "M(Statistical)": M, "task": task, "target": target}]).to_excel(
            w, index=False, sheet_name="summary"
        )

    print(json.dumps({"output": str(out_path), "N": N, "M": M, "task": task}, ensure_ascii=False))

if __name__ == "__main__":
    main()
