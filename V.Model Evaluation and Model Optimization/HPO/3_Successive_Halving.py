# -*- coding: utf-8 -*-
"""
3_Successive_Halving.py
功能：
  - 使用 Successive Halving (HalvingGridSearchCV) 进行超参数优化
  - 默认读取当前目录 DATA.xlsx（最后一列为目标列）
  - 自动处理多工作表 Excel 文件
  - 输出到 Data Splitting/3_Successive_Halving/
兼容性：
  - 完全兼容 Python 3.8+
  - 已修复 resource 参数冲突问题
"""

import argparse, json, sys, datetime, warnings, joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

# 启用实验性功能
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import HalvingGridSearchCV, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")

# ==== 辅助函数 ====
def now(): return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)

def load_xy(path: str, sheet: Optional[str], target: Optional[str]):
    """从 Excel 加载数据，自动识别首个工作表"""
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
    """返回模型与参数网格"""
    name = name.lower()
    if name == "rf":
        model = RandomForestRegressor(random_state=random_state)
        param_grid = {
            "n_estimators": [200, 400, 800, 1200],
            "max_depth": [None, 6, 12, 18],
            "min_samples_split": [2, 5, 10],
        }
        return model, param_grid, "RandomForestRegressor"
    elif name == "xgb":
        try:
            from xgboost import XGBRegressor
            model = XGBRegressor(random_state=random_state, tree_method="hist", n_jobs=1)
            param_grid = {
                "n_estimators": [200, 400, 800, 1200],
                "max_depth": [3, 5, 8],
                "learning_rate": [0.01, 0.05, 0.1],
            }
            return model, param_grid, "XGBRegressor"
        except Exception as e:
            print(f"[{now()}] ⚠️ xgboost 不可用，自动回退到 RandomForest。原因：{e}")
            return pick_model("rf", random_state)
    elif name == "svr":
        model = SVR()
        param_grid = {
            "kernel": ["rbf"],
            "C": [0.1, 1, 10, 100],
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
    parser = argparse.ArgumentParser(description="执行 Successive Halving 超参数搜索")
    parser.add_argument("--input", default="DATA.xlsx")
    parser.add_argument("--sheet", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--model", default="rf", choices=["rf","xgb","svr","ridge"])
    parser.add_argument("--scoring", default="r2")
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--factor", type=float, default=3)
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    # 输出目录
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

    # === 数据加载 ===
    X, y, df = load_xy(args.input, args.sheet, args.target)
    log(f"✅ 数据加载完成：X={X.shape}, y={y.shape}")

    # === 模型选择 ===
    model, param_grid, model_name = pick_model(args.model, args.random_state)
    log(f"✅ 模型选择：{model_name}")
    log(f"参数组合数（网格维度）：{sum(len(v) for v in param_grid.values())}")

    # === 构建交叉验证与 Successive Halving ===
    cv = KFold(n_splits=args.cv, shuffle=True, random_state=args.random_state)
    hs = HalvingGridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring=args.scoring,
        cv=cv,
        factor=args.factor,
        n_jobs=args.n_jobs,
        refit=True,
        verbose=1,
        return_train_score=True,   # ✅ 已移除 resource/max_resources
    )

    # === 执行优化 ===
    hs.fit(X, y)

    # === 保存结果 ===
    pd.DataFrame(hs.cv_results_).to_csv(out_dir / "cv_results.csv", index=False, encoding="utf-8")
    with open(out_dir / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(hs.best_params_, f, ensure_ascii=False, indent=2)
    joblib.dump(hs.best_estimator_, out_dir / "best_model.pkl")

    # === 摘要输出 ===
    summary_text = (
        f"{script_name}\n"
        f"- 模型类型: {model_name}\n"
        f"- 最优评分 ({args.scoring}): {hs.best_score_:.6f}\n"
        f"- 最优参数: {json.dumps(hs.best_params_, ensure_ascii=False)}\n"
        f"- 输入文件: {args.input}\n"
        f"- 目标列: {args.target if args.target else df.columns[-1]}\n"
    )
    with open(out_dir / "README.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)

    log("✅ Successive Halving 搜索完成！")
    log(f"最优参数: {hs.best_params_}")
    log(f"最优评分 ({args.scoring}): {hs.best_score_:.6f}")
    log(f"最优模型保存路径：{out_dir / 'best_model.pkl'}")

    print("\n" + "=" * 70)
    print("✅ 最优模型摘要")
    print(f"模型类型：{model_name}")
    print(f"最优参数：{hs.best_params_}")
    print(f"最优得分 ({args.scoring})：{hs.best_score_:.6f}")
    print(f"输出目录：{out_dir}")
    print("=" * 70)

if __name__ == "__main__":
    main()
