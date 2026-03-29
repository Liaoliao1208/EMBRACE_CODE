# -*- coding: utf-8 -*-
"""
1_Set_Goal_Performance.py
=========================================================
功能（中文）：
    检查模型是否达到预设性能目标。
    自动识别任务类型（分类/回归），并计算核心指标（R² 或 Accuracy）。

Function (English):
    Evaluate whether model performance meets the predefined goal.
    Automatically detect task type (classification/regression) and compute R² or Accuracy.
"""
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import r2_score, accuracy_score

# ======================================================
# 🔧 全局路径定义
# ======================================================
SCRIPT_NAME = "1_Set_Goal_Performance"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR / "Data_Evaluation_Templates" / "DATA.xlsx"
OUT_DIR = Path("Data Splitting") / SCRIPT_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ======================================================
# 🧠 自动任务识别函数
# ======================================================
def infer_task(y_true: pd.Series) -> str:
    """根据真实值判断任务类型"""
    if y_true.nunique() <= max(20, int(0.05 * len(y_true))):
        return "classification"
    return "regression"


# ======================================================
# 🧮 核心评估逻辑
# ======================================================
def evaluate(df: pd.DataFrame, goal: float = 0.8):
    y_true, y_pred = df.iloc[:, 0].copy(), df.iloc[:, -1].copy()

    # 清洗类型，确保为 float
    y_true = pd.to_numeric(y_true, errors="coerce")
    y_pred = pd.to_numeric(y_pred, errors="coerce")
    y_true = y_true.dropna()
    y_pred = y_pred.dropna()

    task = infer_task(y_true)

    # ✅ 如果任务是分类，且预测值为连续概率
    if task == "classification":
        # 检查预测值是否连续
        if np.issubdtype(y_pred.dtype, np.floating) and (
            y_pred.max() > 1 or y_pred.min() < 0 or len(np.unique(y_pred)) > 2
        ):
            print("⚠️ 检测到连续预测值，按阈值0.5自动转换为离散标签。")
            y_pred = (y_pred >= 0.5).astype(int)

        # 再强制转换为 int 避免混型错误
        y_true = y_true.astype(int)
        y_pred = y_pred.astype(int)

    # 根据任务类型选择指标
    if task == "regression":
        metric = r2_score(y_true, y_pred)
        metric_name = "R2"
    else:
        metric = accuracy_score(y_true, y_pred)
        metric_name = "Accuracy"

    meets = metric >= goal
    return pd.DataFrame([{
        "task": task,
        "metric": metric_name,
        "goal": goal,
        "achieved": metric,
        "meets_goal": meets
    }])


# ======================================================
# 🚀 主函数
# ======================================================
def main():
    parser = argparse.ArgumentParser(description="Check if model performance meets target.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--goal", type=float, default=0.8)
    args = parser.parse_args()

    df = pd.read_excel(args.input)
    result = evaluate(df, args.goal)

    out_xlsx = OUT_DIR / f"{SCRIPT_NAME}.xlsx"
    out_txt = OUT_DIR / f"{SCRIPT_NAME}_summary.txt"

    result.to_excel(out_xlsx, index=False)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(result.to_string(index=False))

    print(f"✅ {SCRIPT_NAME} 完成，结果已保存至：{out_xlsx.resolve()}")


if __name__ == "__main__":
    main()
