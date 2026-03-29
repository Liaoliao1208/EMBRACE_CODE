# -*- coding: utf-8 -*-
"""
2_Replicated_Modeling_Process.py
在固定随机种子与确定性配置下，重复完整建模流程，验证可复现性（字节级一致性）
"""
import argparse, os, json, hashlib, warnings
from pathlib import Path
from typing import Optional
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
import joblib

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

def checksum_bytes(b: bytes): return hashlib.sha256(b).hexdigest()
def checksum_array(arr): return checksum_bytes(np.ascontiguousarray(arr).tobytes())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="DATA.xlsx")
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--target", default="y")
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--replicates", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_root", default="Data Splitting")
    args = ap.parse_args()

    # 尽可能确定性
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    np.random.seed(args.seed)

    X, y = load_xy(args.input, args.sheet, args.target if args.target else None)
    task_cls = is_classification(y)
    folder = Path(args.output_root) / Path(__file__).stem
    ensure_dir(folder)

    if task_cls and not pd.api.types.is_numeric_dtype(y):
        y = y.astype("category").cat.codes

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed,
        stratify=y if task_cls else None
    )
    split_cksum = checksum_array(Xtr.values)
    json.dump({"split_checksum": split_cksum}, open(folder / f"{Path(__file__).stem}_split.json", "w"), indent=2)

    model_cksum_list, pred_cksum_list, metrics = [], [], []

    for r in range(args.replicates):
        if task_cls:
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200, random_state=args.seed))
            model.fit(Xtr, ytr)
            yhat = model.predict(Xte)
            metric = accuracy_score(yte, yhat)
        else:
            model = make_pipeline(StandardScaler(), Ridge())  # Ridge 无 random_state
            model.fit(Xtr, ytr)
            yhat = model.predict(Xte)
            metric = r2_score(yte, yhat)

        tmp_path = folder / f"rep_{r}_model.pkl"
        joblib.dump(model, tmp_path)
        model_cksum_list.append(checksum_bytes(Path(tmp_path).read_bytes()))
        pred_cksum_list.append(checksum_array(np.asarray(yhat)))
        metrics.append(metric)

    out_df = pd.DataFrame({
        "replicate": list(range(args.replicates)),
        "model_sha256": model_cksum_list,
        "pred_sha256": pred_cksum_list,
        "metric": metrics
    })
    out_df.to_csv(folder / f"{Path(__file__).stem}_replicate_hashes.csv", index=False)

    verdict = {
        "all_models_identical": len(set(model_cksum_list))==1,
        "all_predictions_identical": len(set(pred_cksum_list))==1,
        "metric_mean": float(np.mean(metrics)),
        "metric_std": float(np.std(metrics))
    }
    json.dump(verdict, open(folder / f"{Path(__file__).stem}_verdict.json", "w"), indent=2)
    print("Reproducibility verdict:", verdict)
    print("Saved to:", folder)

if __name__ == "__main__":
    main()
