# -*- coding: utf-8 -*-
"""
06_ordinal_encoding.py
对给定的有序分类列进行有序编码。
用法：
--orders-json 指定一个 JSON 文件，格式：
{
  "education": ["primary","middle","high","bachelor","master","phd"],
  "size": ["xs","s","m","l","xl"]
}
未提供时尝试使用常见序列模板自动匹配。
"""
import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd

OUTDIR = Path("FeatureEngineering")
OUTNAME = "06_ordinal_encoding.xlsx"

TEMPLATES = [
    ["low","medium","high"],
    ["bad","average","good","excellent"],
    ["poor","fair","good","very good","excellent"],
    ["xs","s","m","l","xl","xxl"]
]

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def safe_read(path: str) -> pd.DataFrame:
    ext = Path(path).suffix.lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported input format: {ext}")

def try_infer_order(values):
    vals = [v for v in values if isinstance(v, str)]
    if not vals: return None
    vset = set(vals)
    best = None
    for tpl in TEMPLATES:
        if vset.issubset(set(tpl)):
            best = tpl
            break
    return best

def encode_series(s: pd.Series, order: list):
    pos = {v: i for i, v in enumerate(order)}
    return s.map(lambda v: pos.get(v, np.nan))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="DATA.xlsx")
    ap.add_argument("--orders-json", default="", help="指定有序映射的 JSON 文件")
    args = ap.parse_args()

    df = safe_read(args.input)
    obj_cols = df.select_dtypes(include=["object","category"]).columns.tolist()

    orders = {}
    if args.orders_json:
        with open(args.orders_json, "r", encoding="utf-8") as f:
            orders = json.load(f)

    for c in obj_cols:
        col_vals = df[c].dropna().astype(str).str.lower()
        if c in orders:
            order = [str(v).lower() for v in orders[c]]
        else:
            order = try_infer_order(col_vals.unique().tolist())
        if order:
            df[c + "_ord"] = encode_series(col_vals, order)
    ensure_dir(OUTDIR)
    df.to_excel(OUTDIR / OUTNAME, index=False)
    print(f"[OK] 已保存：{OUTDIR / OUTNAME}")

if __name__ == "__main__":
    main()
