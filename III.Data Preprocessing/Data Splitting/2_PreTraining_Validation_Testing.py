# -*- coding: utf-8 -*-
"""
3_CV_Testing.py
先留出测试集，再对训练集做 K 折交叉验证（可选分层）。
输出目录：Data Splitting/3_CV_Testing/
默认输入：DATA.xlsx
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold

def read_table(p: str) -> pd.DataFrame:
    suf = Path(p).suffix.lower()
    if suf in [".xlsx", ".xls"]: return pd.read_excel(p)
    if suf == ".csv": return pd.read_csv(p)
    raise ValueError(f"不支持的文件类型: {suf}")

def main():
    ap = argparse.ArgumentParser(description="Cross-Validation with Holdout Test")
    ap.add_argument("--input", default="DATA.xlsx")
    ap.add_argument("--target", default=None)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_root", default="Data Splitting")
    args = ap.parse_args()

    p = Path(args.input)
    if not p.exists():
        print(f"[警告] 未找到 {p}，请放置 DATA.xlsx 或显式传 --input")
        return

    np.random.seed(args.seed)
    df = read_table(str(p))
    outdir = Path(args.output_root) / "3_CV_Testing"
    outdir.mkdir(parents=True, exist_ok=True)

    strat = None
    if args.target and args.target in df.columns:
        y = df[args.target]
        if y.dtype == "object" or y.nunique() <= 20:
            strat = y

    train_df, test_df = train_test_split(
        df, test_size=args.test_size, random_state=args.seed, stratify=strat
    )
    test_df.to_csv(outdir / "test.csv", index=False)

    if strat is not None:
        kf = StratifiedKFold(n_splits=args.k, shuffle=True, random_state=args.seed)
        splits = kf.split(train_df, train_df[args.target])
    else:
        kf = KFold(n_splits=args.k, shuffle=True, random_state=args.seed)
        splits = kf.split(train_df)

    folds = []
    for i, (tr_idx, va_idx) in enumerate(splits, start=1):
        tr, va = train_df.iloc[tr_idx], train_df.iloc[va_idx]
        tr.to_csv(outdir / f"fold_{i}_train.csv", index=False)
        va.to_csv(outdir / f"fold_{i}_valid.csv", index=False)
        folds.append({"fold": i, "train_rows": len(tr), "valid_rows": len(va)})

    json.dump({
        "method": "Cross-Validation-Testing",
        "input": str(p), "rows_total": len(df),
        "rows_train_total": len(train_df), "rows_test": len(test_df),
        "k": args.k, "seed": args.seed, "target": args.target,
        "stratified": strat is not None, "folds": folds
    }, open(outdir / "summary.json", "w"), indent=2, ensure_ascii=False)
    print(f"[OK] Saved to: {outdir}")

if __name__ == "__main__":
    main()
