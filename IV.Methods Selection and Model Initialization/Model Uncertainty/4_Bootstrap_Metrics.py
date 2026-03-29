# -*- coding: utf-8 -*-
"""
4_Bootstrap_Metrics.py
使用自助法(bootstrap)评估模型指标的置信区间
分类：accuracy /（二分类时 AUC）；回归：R2
"""
import argparse, warnings, random
from pathlib import Path
from typing import Optional
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score, r2_score

warnings.filterwarnings("ignore")

def ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)

def load_xy(path: str, sheet: Optional[str], target: Optional[str]):
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path, sheet_name=sheet) if sheet else pd.read_excel(path)
    if target and target in df.columns:
        y = df[target]; X = df.drop(columns=[target])
    else:
        y = df.iloc[:, -1]; X = df.iloc[:, :-1]
    return X, y

def is_classification(y: pd.Series):
    if pd.api.types.is_integer_dtype(y) or pd.api.types.is_bool_dtype(y) or y.nunique()<=20:
        return True
    return pd.api.types.is_object_dtype(y) or pd.api.types.is_categorical_dtype(y)

def ci_from_samples(samples, alpha=0.05):
    lo = np.quantile(samples, alpha/2.0)
    hi = np.quantile(samples, 1.0 - alpha/2.0)
    return float(lo), float(hi)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="DATA.xlsx")
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--target", default="y")
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_root", default="Data Splitting")
    args = ap.parse_args()

    np.random.seed(args.seed); random.seed(args.seed)

    X, Y = load_xy(args.input, args.sheet, args.target if args.target else None)
    folder = Path(args.output_root) / Path(__file__).stem
    ensure_dir(folder)

    task_cls = is_classification(Y)
    y = Y
    if task_cls and not pd.api.types.is_numeric_dtype(y):
        y = y.astype("category").cat.codes

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed,
        stratify=y if task_cls else None
    )

    scores_main, aucs = [], []

    for b in range(args.bootstrap):
        idx = np.random.choice(len(Xtr), size=len(Xtr), replace=True)
        Xb, yb = Xtr.iloc[idx], ytr.iloc[idx]

        if task_cls:
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, random_state=args.seed))
            model.fit(Xb, yb)
            ypred = model.predict(Xte)
            scores_main.append(accuracy_score(yte, ypred))
            if y.nunique() == 2:
                try:
                    p1 = model.predict_proba(Xte)[:, 1]
                    aucs.append(roc_auc_score(yte, p1))
                except Exception:
                    pass
        else:
            model = make_pipeline(StandardScaler(), Ridge())  # Ridge 无 random_state
            model.fit(Xb, yb)
            ypred = model.predict(Xte)
            scores_main.append(r2_score(yte, ypred))

    metric_name = "accuracy" if task_cls else "r2"
    s = np.array(scores_main)
    ci_lo, ci_hi = ci_from_samples(s, alpha=0.05)

    pd.DataFrame({metric_name: s}).to_csv(folder / f"{Path(__file__).stem}_{metric_name}_bootstrap.csv", index=False)

    plt.figure()
    plt.hist(s, bins=20)
    plt.xlabel(metric_name); plt.ylabel("count"); plt.title("Bootstrap {} distribution".format(metric_name))
    plt.tight_layout()
    plt.savefig(folder / f"{Path(__file__).stem}_{metric_name}_hist.png", dpi=300)

    summary = {
        "bootstrap_n": int(len(s)),
        "{}_mean".format(metric_name): float(np.mean(s)),
        "{}_std".format(metric_name): float(np.std(s)),
        "{}_95CI_low".format(metric_name): ci_lo,
        "{}_95CI_high".format(metric_name): ci_hi
    }

    if task_cls and y.nunique()==2 and len(aucs)>0:
        aucs = np.array(aucs)
        auc_lo, auc_hi = ci_from_samples(aucs, alpha=0.05)
        pd.DataFrame({"auc": aucs}).to_csv(folder / f"{Path(__file__).stem}_auc_bootstrap.csv", index=False)
        plt.figure()
        plt.hist(aucs, bins=20)
        plt.xlabel("AUC"); plt.ylabel("count"); plt.title("Bootstrap AUC distribution")
        plt.tight_layout()
        plt.savefig(folder / f"{Path(__file__).stem}_auc_hist.png", dpi=300)
        summary.update({
            "auc_mean": float(np.mean(aucs)),
            "auc_std": float(np.std(aucs)),
            "auc_95CI_low": auc_lo,
            "auc_95CI_high": auc_hi
        })

    pd.Series(summary).to_csv(folder / f"{Path(__file__).stem}_summary.csv")
    print("Saved to:", folder)

if __name__ == "__main__":
    main()
