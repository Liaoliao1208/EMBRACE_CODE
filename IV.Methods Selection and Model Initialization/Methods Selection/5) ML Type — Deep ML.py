# -*- coding: utf-8 -*-
"""
MS5_Type_DeepML.py
Only: ML Type = Deep ML
- 读取 DATA.xlsx 并推断任务类型
- 推荐深度学习类表格方法（仅 Deep ML 类型）
- 输出到 Data Splitting/MS5_Type_DeepML.xlsx
"""

import argparse
import json
from pathlib import Path
import pandas as pd

DEFAULT_INPUT = "DATA.xlsx"
OUTPUT_DIR = Path("Data Splitting")

DEEP_SET = [
    ("TabNet", "Neural Network", 0),
    ("ResNet-Tabular", "Neural Network", 0),
    ("Wide&Deep", "Neural Network", 0),
    ("Transformer-Tabular", "Neural Network", 0),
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
    for name, family, is_stat in DEEP_SET:
        rows.append({
            "method_name": name,
            "family": family,
            "type": "Deep ML",
            "task_supported": "both",
            "is_statistical": int(is_stat),
            "reason": f"{name} 属于深度学习；在大样本/复杂非线性特征下对{task}有潜力。"
        })

    out_df = pd.DataFrame(rows)
    N = int((out_df["is_statistical"] == 0).sum())
    M = int((out_df["is_statistical"] == 1).sum())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "MS5_Type_DeepML.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as w:
        out_df.to_excel(w, index=False, sheet_name="candidates")
        pd.DataFrame([{"N(ML)": N, "M(Statistical)": M, "task": task, "target": target}]).to_excel(
            w, index=False, sheet_name="summary"
        )

    print(json.dumps({"output": str(out_path), "N": N, "M": M, "task": task}, ensure_ascii=False))

if __name__ == "__main__":
    main()
