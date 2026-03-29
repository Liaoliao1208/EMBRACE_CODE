# -*- coding: utf-8 -*-
"""
data_augmentation.py
仅负责 Data Augmentation（表格型通用增强）：
- 对数值列添加高斯噪声（按列标准差的比例）
- 对类别列以给定概率随机替换为同列的其他观察值（不引入新类别）
- 生成指定倍数的增强样本，并与原始数据按行合并
- 读入 DATA.xlsx / .csv，输出 enrichment/data_augmentation.xlsx
注意：此脚本不做类别平衡（那是 data_balancing.py 的职责）。
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def load_df(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    elif suffix in [".csv", ".tsv"]:
        sep = "," if suffix == ".csv" else "\t"
        return pd.read_csv(path, sep=sep)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

def save_xlsx(df: pd.DataFrame, path: str):
    ensure_dir(Path(path).parent)
    df.to_excel(path, index=False)

def infer_numeric_cols(df: pd.DataFrame):
    return df.select_dtypes(include=[np.number]).columns.tolist()

def augment(df: pd.DataFrame, times: int, num_noise: float, cat_p: float, random_state: int) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    num_cols = infer_numeric_cols(df)
    cat_cols = [c for c in df.columns if c not in num_cols]

    new_rows = []
    for _ in range(times):
        aug = df.copy()
        # 数值噪声
        if num_cols:
            std = aug[num_cols].std(ddof=0).replace(0, 1e-12)
            noise = rng.normal(loc=0.0, scale=(std * num_noise).values, size=aug[num_cols].shape)
            aug[num_cols] = aug[num_cols] + noise
        # 类别扰动：按概率从该列现有值中随机替换
        for c in cat_cols:
            mask = rng.random(aug.shape[0]) < cat_p
            unique_vals = aug[c].dropna().unique()
            if unique_vals.size > 0:
                repl = rng.choice(unique_vals, size=int(mask.sum()), replace=True)
                aug.loc[mask, c] = repl
        new_rows.append(aug)

    if new_rows:
        out = pd.concat([df] + new_rows, axis=0, ignore_index=True)
    else:
        out = df.copy()
    return out

def main():
    parser = argparse.ArgumentParser(description="Data Augmentation (独立脚本)")
    parser.add_argument("--input", default="DATA.xlsx", help="输入数据路径 (.xlsx/.csv)")
    parser.add_argument("--times", type=int, default=1, help="增强倍数：在原始基础上额外生成 times 份")
    parser.add_argument("--num-noise", type=float, default=0.05, help="对数值列添加噪声的比例（列标准差的比例）")
    parser.add_argument("--cat-p", type=float, default=0.05, help="对类别列进行随机替换的概率（0~1）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--output-dir", default="enrichment", help="输出目录，固定为 enrichment 也可覆盖")
    args = parser.parse_args()

    df = load_df(args.input)
    out_df = augment(df, times=args.times, num_noise=args.num_noise, cat_p=args.cat_p, random_state=args.seed)

    out_dir = Path(args.output_dir); ensure_dir(out_dir)
    out_path = out_dir / "data_augmentation.xlsx"
    save_xlsx(out_df, str(out_path))
    print(f"[OK] Saved: {out_path.resolve()}")

if __name__ == "__main__":
    main()
