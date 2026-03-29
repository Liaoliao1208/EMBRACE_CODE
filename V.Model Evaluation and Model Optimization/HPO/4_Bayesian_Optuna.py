# -*- coding: utf-8 -*-
"""
4_Bayesian_Optuna_v2.py
功能：
  - 使用 Optuna 实现贝叶斯优化（TPE 采样）
  - 自动识别多工作表 Excel
  - 增加容错逻辑与日志输出
  - 修复 sklearn>=1.3 中 RandomForestRegressor 不支持 'auto' 问题
输出：
  - Data Splitting/4_Bayesian_Optuna/
兼容性：
  - Python 3.8+
"""

import argparse, json, sys, datetime, warnings, joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")

# ==== 基础函数 ====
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

# ==== 主函数 ====
def main():
    # 检查 optuna
    try:
        import optuna
    except ImportError:
        print(f"[{now()}] ❌ 未检测到 optuna，请先执行：pip install optuna")
        sys.exit(2)

    parser = argparse.ArgumentParser(description="执行贝叶斯超参数优化（Optuna）")
    parser.add_argument("--input", default="DATA.xlsx")
    parser.add_argument("--sheet", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--model", default="rf", choices=["rf","xgb","svr","ridge"])
    parser.add_argument("--scoring", default="r2")
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--n_trials", type=int, default=80)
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
    log(f"✅ 数据加载成功：X={X.shape}, y={y.shape}")

    # === 定义模型构建函数 ===
    def build_model(trial):
        name = args.model.lower()
        if name == "rf":
            return RandomForestRegressor(
                n_estimators=trial.suggest_int("n_estimators", 200, 1200),
                max_depth=trial.suggest_int("max_depth", 3, 24),
                min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                # ✅ 修复 auto 错误
                max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 0.7, None]),
                random_state=args.random_state,
                n_jobs=1,
            )
        elif name == "xgb":
            try:
                from xgboost import XGBRegressor
                return XGBRegressor(
                    n_estimators=trial.suggest_int("n_estimators", 200, 1200),
                    max_depth=trial.suggest_int("max_depth", 3, 10),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    subsample=trial.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    reg_lambda=trial.suggest_float("reg_lambda", 0.0, 10.0),
                    random_state=args.random_state,
                    tree_method="hist",
                    n_jobs=1,
                )
            except Exception as e:
                raise RuntimeError(f"xgboost 不可用：{e}")
        elif name == "svr":
            return SVR(
                kernel="rbf",
                C=trial.suggest_float("C", 0.1, 200.0, log=True),
                epsilon=trial.suggest_float("epsilon", 0.01, 1.0, log=True),
                gamma=trial.suggest_categorical("gamma", ["scale", "auto"])
            )
        elif name == "ridge":
            return Ridge(alpha=trial.suggest_float("alpha", 0.001, 200.0, log=True))
        else:
            raise ValueError(f"未知模型类型: {args.model}")

    cv = KFold(n_splits=args.cv, shuffle=True, random_state=args.random_state)

    # === 定义目标函数（带容错） ===
    def objective(trial):
        try:
            model = build_model(trial)
            scores = cross_val_score(model, X, y, scoring=args.scoring, cv=cv, n_jobs=args.n_jobs)
            return scores.mean()
        except Exception as e:
            log(f"⚠️ Trial 失败：{e}")
            return -9999.0  # 返回极低分数，不中断搜索

    # === 执行优化 ===
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.random_state)
    )
    log(f"开始 Optuna 搜索：n_trials={args.n_trials}, 模型={args.model}")
    study.optimize(objective, n_trials=args.n_trials, n_jobs=1, gc_after_trial=True)

    log(f"✅ 最优得分 ({args.scoring})={study.best_value:.6f}")
    log(f"✅ 最优参数: {study.best_params}")

    # === 重新训练最优模型 ===
    class DummyTrial:
        def __init__(self, params): self.params = params
        def suggest_int(self, k,a,b): return int(self.params[k])
        def suggest_float(self, k,a,b,log=False): return float(self.params[k])
        def suggest_categorical(self, k,choices): return self.params[k]
    best_model = build_model(DummyTrial(study.best_params))
    best_model.fit(X, y)

    # === 保存结果 ===
    joblib.dump(best_model, out_dir / "best_model.pkl")
    with open(out_dir / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(study.best_params, f, ensure_ascii=False, indent=2)
    study.trials_dataframe().to_csv(out_dir / "cv_results.csv", index=False, encoding="utf-8")

    # === 摘要文件 ===
    summary_text = (
        f"{script_name}\n"
        f"- 模型类型: {args.model}\n"
        f"- 最优评分 ({args.scoring}): {study.best_value:.6f}\n"
        f"- 最优参数: {json.dumps(study.best_params, ensure_ascii=False)}\n"
        f"- 输入文件: {args.input}\n"
        f"- 目标列: {args.target if args.target else df.columns[-1]}\n"
    )
    with open(out_dir / "README.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)

    log("✅ 贝叶斯优化完成！")
    log(f"最优模型保存路径：{out_dir / 'best_model.pkl'}")

    print("\n" + "=" * 70)
    print("✅ 最优模型摘要")
    print(f"模型类型：{args.model}")
    print(f"最优参数：{study.best_params}")
    print(f"最优得分 ({args.scoring})：{study.best_value:.6f}")
    print(f"输出目录：{out_dir}")
    print("=" * 70)

if __name__ == "__main__":
    main()
