# -*- coding: utf-8 -*-
"""
MS4_Type_ShallowML.py
Only: ML Type = Shallow ML
- 读取 DATA.xlsx 并推断任务类型
- 推荐浅层 ML 方法（含若干统计模型）
- 输出到 Data Splitting/MS4_Type_ShallowML.xlsx
"""

import argparse
import json
from pathlib import Path
import pandas as pd

DEFAULT_INPUT = "DATA.xlsx"
OUTPUT_DIR = Path("Data Splitting")

SHALLOW_SET = [
    ("Logistic/Linear Regression (Ridge/Lasso/ElasticNet)", "Others", 1),
    ("SVM (SVC/SVR)", "Others", 0),
    ("kNN", "Others", 0),
    ("NaiveBayes", "Others", 1),
    ("DecisionTree", "Tree-based", 0),
    ("RandomForest / ExtraTrees", "Tree-based", 0),
    ("GradientBoosting", "Tree-based", 0),
    ("XGBoost / LightGBM / CatBoost", "Tree-based", 0),
    ("MLP (shallow)", "Neural Network", 0),
]

def infer_task_type(y: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(y):
        return "classification" if y.nunique(dropna=True) <= 20 else "regression"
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
    for name, family, is_stat in SHALLOW_SET:
        rows.append({
            "method_name": name,
            "family": family,
            "type": "Shallow ML",
            "task_supported": "both",
            "is_statistical": int(is_stat),
            "reason": f"{name} 属于浅层方法；数据量较小、特征工程充分时表现稳定（{task}）。"
        })

    out_df = pd.DataFrame(rows)
    N = int((out_df["is_statistical"] == 0).sum())
    M = int((out_df["is_statistical"] == 1).sum())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "MS4_Type_ShallowML.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as w:
        out_df.to_excel(w, index=False, sheet_name="candidates")
        pd.DataFrame([{"N(ML)": N, "M(Statistical)": M, "task": task, "target": target}]).to_excel(
            w, index=False, sheet_name="summary"
        )

    print(json.dumps({"output": str(out_path), "N": N, "M": M, "task": task}, ensure_ascii=False))

if __name__ == "__main__":
    main()
