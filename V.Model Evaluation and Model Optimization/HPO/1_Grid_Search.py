# -*- coding: utf-8 -*-
"""
1_Grid_Search.py
功能：
  - 执行超参数网格搜索 (GridSearchCV)
  - 默认读取当前目录 DATA.xlsx（最后一列为目标列）
  - 结果保存到 Data Splitting/1_Grid_Search/
兼容性：
  - 兼容 Python 3.8+
  - 自动处理多工作表 Excel 文件
"""

import argparse, json, sys, datetime, warnings, joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")

# ==== 辅助函数 ====
def now() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def ensure_dir(p: Path):
    """确保目录存在"""
    p.mkdir(parents=True, exist_ok=True)

def load_xy(path: str, sheet: Optional[str], target: Optional[str]):
    """
    从 Excel 加载数据。
    - 若指定 sheet 名，则只读该表；
    - 若未指定，则自动读取第一个工作表；
    - 默认最后一列为目标列。
    """
    # 读取 Excel
    df_obj = pd.read_excel(path, sheet_name=sheet)

    # 若返回 dict（多表情况），取第一个表
    if isinstance(df_obj, dict):
        first_sheet_name = list(df_obj.keys())[0]
        df = df_obj[first_sheet_name]
        print(f"[{now()}] 检测到多工作表文件，自动使用第一个表：{first_sheet_name}")
    else:
        df = df_obj

    if not isinstance(df, pd.DataFrame):
        raise TypeError("输入文件无法解析为 DataFrame，请检查 Excel 内容。")

    # 若未指定目标列，默认取最后一列
    if target is None:
        target = df.columns[-1]

    y = df[target].values
    X = df.drop(columns=[target]).values
    return X, y, df

def pick_model(name: str, random_state: int):
    """返回模型与参数网格"""
    name = name.lower()
    if name == "rf":
        model = RandomForestRegressor(random_state=random_state)
        param_grid = {
            "n_estimators": [200, 400, 800],
            "max_depth": [None, 6, 12, 18],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["auto", "sqrt", 0.5],
        }
        return model, param_grid, "RandomForestRegressor"
    elif name == "xgb":
        try:
            from xgboost import XGBRegressor
            model = XGBRegressor(random_state=random_state, tree_method="hist", n_jobs=1)
            param_grid = {
                "n_estimators": [200, 400, 800],
                "max_depth": [3, 5, 8],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "subsample": [0.6, 0.8, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0],
                "reg_lambda": [0, 1, 5, 10],
            }
            return model, param_grid, "XGBRegressor"
        except Exception as e:
            print(f"[{now()}] ⚠️ 警告: xgboost 不可用，自动回退到 RandomForest。原因：{e}")
            return pick_model("rf", random_state)
    elif name == "svr":
        model = SVR()
        param_grid = {
            "kernel": ["rbf", "poly"],
            "C": [0.1, 1, 10, 100],
            "gamma": ["scale", "auto"],
            "epsilon": [0.01, 0.1, 0.5],
        }
        return model, param_grid, "SVR"
    elif name == "ridge":
        model = Ridge()
        param_grid = {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}
        return model, param_grid, "Ridge"
    else:
        raise ValueError(f"未知模型类型: {name}")

# ==== 主流程 ====
def main():
    parser = argparse.ArgumentParser(description="执行网格搜索超参数优化")
    parser.add_argument("--input", default="DATA.xlsx", help="输入 Excel 文件（默认当前目录）")
    parser.add_argument("--sheet", default=None, help="工作表名（默认首个）")
    parser.add_argument("--target", default=None, help="目标列名（默认最后一列）")
    parser.add_argument("--model", default="rf", choices=["rf", "xgb", "svr", "ridge"])
    parser.add_argument("--scoring", default="r2", help="评分指标（默认 r2）")
    parser.add_argument("--cv", type=int, default=5, help="交叉验证折数（默认 5）")
    parser.add_argument("--n_jobs", type=int, default=-1, help="并行线程数（默认 -1）")
    parser.add_argument("--random_state", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    # === 设置输出目录 ===
    script_name = Path(__file__).stem
    out_dir = Path("Data Splitting") / script_name
    ensure_dir(out_dir)
    log_path = out_dir / "run_log.txt"

    # === 日志函数 ===
    def log(msg: str):
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{now()}] {msg}\n")
        print(f"[{now()}] {msg}")

    log(f"脚本启动：{script_name}")
    log(f"运行参数：{vars(args)}")

    # === 加载数据 ===
    if not Path(args.input).exists():
        log(f"❌ 错误：找不到输入文件 {args.input}")
        sys.exit(2)

    X, y, df = load_xy(args.input, args.sheet, args.target)
    log(f"✅ 数据加载成功：X={X.shape}, y={y.shape}")

    # === 模型与参数网格 ===
    model, param_grid, model_name = pick_model(args.model, args.random_state)
    log(f"✅ 模型选择：{model_name}")
    log(f"参数维度数：{sum(len(v) for v in param_grid.values())}")

    # === 执行网格搜索 ===
    cv = KFold(n_splits=args.cv, shuffle=True, random_state=args.random_state)
    gs = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring=args.scoring,
        n_jobs=args.n_jobs,
        cv=cv,
        refit=True,
        verbose=1,
        return_train_score=True,
    )

    gs.fit(X, y)

    # === 保存结果 ===
    pd.DataFrame(gs.cv_results_).to_csv(out_dir / "cv_results.csv", index=False, encoding="utf-8")
    with open(out_dir / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(gs.best_params_, f, ensure_ascii=False, indent=2)
    joblib.dump(gs.best_estimator_, out_dir / "best_model.pkl")

    # === 摘要输出 ===
    summary_text = (
        f"{script_name}\n"
        f"- 模型类型: {model_name}\n"
        f"- 最优评分 ({args.scoring}): {gs.best_score_:.6f}\n"
        f"- 最优参数: {json.dumps(gs.best_params_, ensure_ascii=False)}\n"
        f"- 输入文件: {args.input}\n"
        f"- 目标列: {args.target if args.target else df.columns[-1]}\n"
    )
    with open(out_dir / "README.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)

    log("✅ 网格搜索完成")
    log(f"最优参数: {gs.best_params_}")
    log(f"最优评分 ({args.scoring}): {gs.best_score_:.6f}")
    log(f"最优模型保存路径：{out_dir / 'best_model.pkl'}")

    print("\n" + "=" * 70)
    print("✅ 最优模型摘要")
    print(f"模型类型：{model_name}")
    print(f"最优参数：{gs.best_params_}")
    print(f"最优得分 ({args.scoring})：{gs.best_score_:.6f}")
    print(f"输出目录：{out_dir}")
    print("=" * 70)

if __name__ == "__main__":
    main()
