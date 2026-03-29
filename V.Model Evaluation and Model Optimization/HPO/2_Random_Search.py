# -*- coding: utf-8 -*-
"""
2_Random_Search.py
功能：
  - 在指定参数范围上执行随机搜索 (RandomizedSearchCV)
  - 默认读取当前目录 DATA.xlsx（最后一列为目标列）
  - 结果保存到 Data Splitting/2_Random_Search/
兼容性：
  - 兼容 Python 3.8+
  - 自动处理多工作表 Excel 文件
"""

import argparse, json, sys, datetime, warnings, joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from sklearn.model_selection import RandomizedSearchCV, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from scipy.stats import randint, uniform

warnings.filterwarnings("ignore")

# ==== 辅助函数 ====
def now(): return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)

def load_xy(path: str, sheet: Optional[str], target: Optional[str]):
    """读取 Excel 数据，自动识别首个工作表"""
    df_obj = pd.read_excel(path, sheet_name=sheet)
    if isinstance(df_obj, dict):
        first_sheet_name = list(df_obj.keys())[0]
        df = df_obj[first_sheet_name]
        print(f"[{now()}] 检测到多工作表文件，自动使用第一个表：{first_sheet_name}")
    else:
        df = df_obj
    if target is None:
        target = df.columns[-1]
    y = df[target].values
    X = df.drop(columns=[target]).values
    return X, y, df

def pick_model(name: str, random_state: int):
    """选择模型和随机分布"""
    name = name.lower()
    if name == "rf":
        model = RandomForestRegressor(random_state=random_state)
        param_dist = {
            "n_estimators": randint(200, 1001),
            "max_depth": [None] + list(range(4, 21)),
            "min_samples_split": randint(2, 21),
            "min_samples_leaf": randint(1, 11),
            "max_features": ["auto", "sqrt", uniform(0.3, 0.7)],
        }
        return model, param_dist, "RandomForestRegressor"
    elif name == "xgb":
        try:
            from xgboost import XGBRegressor
            model = XGBRegressor(random_state=random_state, tree_method="hist", n_jobs=1)
            param_dist = {
                "n_estimators": randint(200, 1001),
                "max_depth": randint(3, 11),
                "learning_rate": uniform(0.01, 0.29),
                "subsample": uniform(0.5, 0.5),
                "colsample_bytree": uniform(0.5, 0.5),
                "reg_lambda": uniform(0.0, 10.0),
            }
            return model, param_dist, "XGBRegressor"
        except Exception as e:
            print(f"[{now()}] ⚠️ 警告: xgboost 不可用，自动回退到 RandomForest。原因：{e}")
            return pick_model("rf", random_state)
    elif name == "svr":
        model = SVR()
        param_dist = {
            "kernel": ["rbf", "poly"],
            "C": uniform(0.1, 100.0),
            "gamma": ["scale", "auto"],
            "epsilon": uniform(0.01, 1.0),
        }
        return model, param_dist, "SVR"
    elif name == "ridge":
        model = Ridge()
        param_dist = {"alpha": uniform(0.001, 100.0)}
        return model, param_dist, "Ridge"
    else:
        raise ValueError(f"未知模型类型: {name}")

# ==== 主流程 ====
def main():
    parser = argparse.ArgumentParser(description="执行随机搜索超参数优化")
    parser.add_argument("--input", default="DATA.xlsx")
    parser.add_argument("--sheet", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--model", default="rf", choices=["rf","xgb","svr","ridge"])
    parser.add_argument("--scoring", default="r2")
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--n_iter", type=int, default=60, help="随机抽样次数")
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    script_name = Path(__file__).stem
    out_dir = Path("Data Splitting") / script_name
    ensure_dir(out_dir)
    log_path = out_dir / "run_log.txt"

    def log(msg):
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{now()}] {msg}\n")
        print(f"[{now()}] {msg}")

    log(f"脚本启动：{script_name}")
    log(f"运行参数：{vars(args)}")

    if not Path(args.input).exists():
        log(f"❌ 错误：找不到输入文件 {args.input}")
        sys.exit(2)

    X, y, df = load_xy(args.input, args.sheet, args.target)
    log(f"✅ 数据加载完成：X={X.shape}, y={y.shape}")

    model, param_dist, model_name = pick_model(args.model, args.random_state)
    log(f"✅ 模型选择：{model_name}；随机抽样 {args.n_iter} 组")

    cv = KFold(n_splits=args.cv, shuffle=True, random_state=args.random_state)
    rs = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=args.n_iter,
        scoring=args.scoring,
        n_jobs=args.n_jobs,
        cv=cv,
        refit=True,
        verbose=1,
        random_state=args.random_state,
        return_train_score=True,
    )

    rs.fit(X, y)
    pd.DataFrame(rs.cv_results_).to_csv(out_dir / "cv_results.csv", index=False, encoding="utf-8")
    with open(out_dir / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(rs.best_params_, f, ensure_ascii=False, indent=2)
    joblib.dump(rs.best_estimator_, out_dir / "best_model.pkl")

    summary_text = (
        f"{script_name}\n"
        f"- 模型: {model_name}\n"
        f"- 最优评分 ({args.scoring}): {rs.best_score_:.6f}\n"
        f"- 最优参数: {json.dumps(rs.best_params_, ensure_ascii=False)}\n"
        f"- 输入文件: {args.input}\n"
        f"- 目标列: {args.target if args.target else df.columns[-1]}\n"
    )
    with open(out_dir / "README.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)

    log("✅ 随机搜索完成")
    log(f"最优参数: {rs.best_params_}")
    log(f"最优评分 ({args.scoring}): {rs.best_score_:.6f}")
    log(f"最优模型保存路径：{out_dir / 'best_model.pkl'}")

    print("\n" + "=" * 70)
    print("✅ 最优模型摘要")
    print(f"模型类型：{model_name}")
    print(f"最优参数：{rs.best_params_}")
    print(f"最优得分 ({args.scoring})：{rs.best_score_:.6f}")
    print(f"输出目录：{out_dir}")
    print("=" * 70)

if __name__ == "__main__":
    main()
