# -*- coding: utf-8 -*-
"""
11_density_increase_preprocess.py
思路：减少稀疏/偏态，提升可用信息密度
- 数值列：对偏度>|skew-threshold| 的列做 Yeo-Johnson（可含负数），失败则降级为 log1p(>=0)
- 分类型：频数编码（frequency encoding）
输出：增强后的数据表 + 变换日志
"""
import argparse, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer

warnings.filterwarnings("ignore")

OUTDIR = Path("FeatureEngineering")
BASENAME = "11_density_increase_preprocess"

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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="DATA.xlsx")
    ap.add_argument("--target", default="Target")
    ap.add_argument("--skew-threshold", type=float, default=1.0)
    args = ap.parse_args()

    df = safe_read(args.input)
    log = []

    # 数值处理
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if args.target in num_cols:
        num_cols.remove(args.target)

    df2 = df.copy()
    for c in num_cols:
        s = pd.to_numeric(df2[c], errors="coerce")
        sk = s.skew(skipna=True)
        if abs(sk) >= args.skew_threshold:
            try:
                pt = PowerTransformer(method="yeo-johnson", standardize=False)
                df2[c] = pt.fit_transform(s.values.reshape(-1,1))
                log.append((c, "yeo-johnson"))
            except Exception:
                s_pos = s.clip(lower=0)
                df2[c] = np.log1p(s_pos)
                log.append((c, "log1p"))

    # 频数编码（不触碰 target）
    obj_cols = df2.select_dtypes(include=["object","category"]).columns.tolist()
    for c in obj_cols:
        vc = df2[c].astype(str).value_counts(dropna=False)
        m = vc / len(df2)
        df2[c + "_freq"] = df2[c].astype(str).map(m).astype(float)

    ensure_dir(OUTDIR)
    df2.to_excel(OUTDIR / f"{BASENAME}.xlsx", index=False)
    pd.DataFrame(log, columns=["column","transform"]).to_excel(OUTDIR / f"{BASENAME}_log.xlsx", index=False)
    print(f"[OK] 已保存：{OUTDIR / (BASENAME+'.xlsx')}；变换日志：{OUTDIR / (BASENAME+'_log.xlsx')}")

if __name__ == "__main__":
    main()
