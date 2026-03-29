# -*- coding: utf-8 -*-
"""
MS2_Family_NeuralNetwork.py
Only: ML Family = Neural Network
- 读取 DATA.xlsx 并推断任务类型
- 推荐神经网络候选（仅限 NN 家族；按 shallow/deep 标注）
- 输出到 Data Splitting/MS2_Family_NeuralNetwork.xlsx
"""

import argparse
import json
from pathlib import Path
import pandas as pd

DEFAULT_INPUT = "DATA.xlsx"
OUTPUT_DIR = Path("Data Splitting")

NN_METHODS = [
    # name, shallow/deep, is_statistical
    ("MLPClassifier/Regressor", "Shallow ML", 0),
    ("TabNet", "Deep ML", 0),
    ("Wide&Deep", "Deep ML", 0),
    ("ResNet-Tabular", "Deep ML", 0),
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
    for name, ml_type, is_stat in NN_METHODS:
        rows.append({
            "method_name": name,
            "family": "Neural Network",
            "type": ml_type,
            "task_supported": "both" if name.startswith("MLP") else "both",
            "is_statistical": int(is_stat),
            "reason": f"{name} 适用于{task}；可通过非线性层捕获复杂关系。"
        })

    out_df = pd.DataFrame(rows)
    N = int((out_df["is_statistical"] == 0).sum())
    M = int((out_df["is_statistical"] == 1).sum())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "MS2_Family_NeuralNetwork.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as w:
        out_df.to_excel(w, index=False, sheet_name="candidates")
        pd.DataFrame([{"N(ML)": N, "M(Statistical)": M, "task": task, "target": target}]).to_excel(
            w, index=False, sheet_name="summary"
        )

    print(json.dumps({"output": str(out_path), "N": N, "M": M, "task": task}, ensure_ascii=False))

if __name__ == "__main__":
    main()
