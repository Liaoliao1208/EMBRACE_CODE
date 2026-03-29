# -*- coding: utf-8 -*-
"""
10_circular_feature_scaling.py
将角度（度/弧度）特征映射为 sin/cos：
--cols "wind_dir,azimuth"
--unit deg|rad
若未提供 --cols，自动推断疑似角度列（基于列名和取值范围）。
输出：FeatureEngineering/10_circular_feature_scaling.xlsx
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

OUTDIR = Path("FeatureEngineering")
OUTNAME = "10_circular_feature_scaling.xlsx"

NAME_HINTS = ("dir", "angle", "azimuth", "bearing")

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

def looks_like_degree_series(s: pd.Series, min_ratio: float = 0.8) -> bool:
    """多数值落在 [0,360] 视为度数角。"""
    x = pd.to_numeric(s, errors="coerce").dropna()
    if x.empty:
        return False
    ratio = ((x >= 0) & (x <= 360)).mean()
    return ratio >= min_ratio

def infer_angle_cols(df: pd.DataFrame) -> list:
    candidates = []
    for c in df.columns:
        # 基于列名的启发式
        lc = str(c).lower().strip()
        name_hit = lc.endswith("_deg") or lc.endswith("_rad") or any(h in lc for h in NAME_HINTS)

        # 数值范围启发式
        is_num = pd.api.types.is_numeric_dtype(df[c])
        range_hit = is_num and looks_like_degree_series(df[c])

        if name_hit or range_hit:
            candidates.append(c)
    # 去掉明显不是数值型的
    return [c for c in candidates if pd.api.types.is_numeric_dtype(df[c])]

def add_sin_cos(df: pd.DataFrame, col: str, unit: str):
    angle = pd.to_numeric(df[col], errors="coerce")
    rad = np.deg2rad(angle) if unit == "deg" else angle
    df[f"{col}_sin"] = np.sin(rad)
    df[f"{col}_cos"] = np.cos(rad)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="DATA.xlsx", help="输入数据文件（xlsx/csv/parquet）")
    ap.add_argument("--cols", default="", help='逗号分隔角度列名，如 "wind_dir,azimuth"；留空则自动推断')
    ap.add_argument("--unit", default="deg", choices=["deg","rad"], help="角度单位（默认 deg）")
    args = ap.parse_args()

    df = safe_read(args.input)

    # 解析用户指定列
    cols = [c.strip() for c in args.cols.split(",") if c.strip()]
    # 自动推断（当未提供 --cols）
    if not cols:
        cols = infer_angle_cols(df)
        if cols:
            print(f"[INFO] 未提供 --cols，自动推断角度列：{cols}（按 {args.unit} 处理）")
        else:
            raise ValueError("未检测到角度列。请用 --cols 指定，例如 --cols \"wind_dir,azimuth\"")

    # 执行转换
    for c in cols:
        if c not in df.columns:
            print(f"[WARN] 列不存在：{c}，跳过")
            continue
        add_sin_cos(df, c, args.unit)

    ensure_dir(OUTDIR)
    outpath = OUTDIR / OUTNAME
    df.to_excel(outpath, index=False)
    print(f"[OK] 已保存：{outpath}")

if __name__ == "__main__":
    main()
