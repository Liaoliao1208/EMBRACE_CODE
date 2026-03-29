# -*- coding: utf-8 -*-
"""
MS1_Family_TreeBased.py
Only: ML Family = Tree-based
- 读取 DATA.xlsx（默认）并推断任务类型（分类/回归）
- 推荐树模型候选（只限 Tree-based 家族）
- 结果输出到 Data Splitting/MS1_Family_TreeBased.xlsx
"""

import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np

DEFAULT_INPUT = "DATA.xlsx"
OUTPUT_DIR = Path("Data Splitting")

TREE_METHODS = [
    # name, shallow/deep, is_statistical(0/1)
    ("DecisionTree", "Shallow ML", 0),
    ("RandomForest", "Shallow ML", 0),
    ("ExtraTrees", "Shallow ML", 0),
    ("GradientBoosting", "Shallow ML", 0),
    ("XGBoost", "Shallow ML", 0),
    ("LightGBM", "Shallow ML", 0),
    ("CatBoost", "Shallow ML", 0),
]

def infer_task_type(y: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(y):
        # 简单启发：<= 20 个唯一值且全为整数 → 分类
        unique = y.dropna().unique()
        if len(unique) <= 20 and np.all(np.mod(unique, 1) == 0):
            return "classification"
        return "regression"
    return "classification"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT, help="默认 DATA.xlsx")
    parser.add_argument("--target", default=None, help="目标列名，默认最后一列")
    args = parser.parse_args()

    df = pd.read_excel(args.input)
    if args.target is None:
        target = df.columns[-1]
    else:
        target = args.target
    X = df.drop(columns=[target])
    y = df[target]
    task = infer_task_type(y)

    rows = []
    for name, ml_type, is_stat in TREE_METHODS:
        rows.append({
            "method_name": name,
            "family": "Tree-based",
            "type": ml_type,
            "task_supported": "both" if name in ["RandomForest","ExtraTrees","XGBoost","LightGBM","CatBoost","GradientBoosting","DecisionTree"] else task,
            "is_statistical": int(is_stat),
            "reason": f"{name} 适用于{task}，具有非线性建模与特征重要性输出能力。"
        })

    out_df = pd.DataFrame(rows)
    N = int((out_df["is_statistical"] == 0).sum())
    M = int((out_df["is_statistical"] == 1).sum())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "MS1_Family_TreeBased.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        out_df.to_excel(writer, index=False, sheet_name="candidates")
        meta = pd.DataFrame([{"N(ML)": N, "M(Statistical)": M, "task": task, "target": target}])
        meta.to_excel(writer, index=False, sheet_name="summary")

    print(json.dumps({"output": str(out_path), "N": N, "M": M, "task": task}, ensure_ascii=False))

if __name__ == "__main__":
    main()
