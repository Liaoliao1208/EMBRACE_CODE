# -*- coding: utf-8 -*-
"""
data_balancing.py
仅负责 Data Balancing（分类任务）：
- 假设存在分类目标列 --target（默认为 'Target'）
- 提供 oversample / undersample / hybrid 三种策略：
  * oversample：将每个类别采样到“最大类别计数”
  * undersample：将每个类别裁剪到“最小类别计数”
  * hybrid：将每个类别采样到 '中位数计数'（折中）
- 不依赖 imblearn，使用 numpy 抽样
- 读入 DATA.xlsx / .csv，输出 enrichment/data_balancing.xlsx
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

def balance(df: pd.DataFrame, target: str, strategy: str, seed: int) -> pd.DataFrame:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")
    rng = np.random.default_rng(seed)
    classes = df[target].dropna().unique()
    if classes.size == 0:
        raise ValueError("No classes found in target column.")
    grouped = {c: df[df[target] == c] for c in classes}
    sizes = {c: len(v) for c, v in grouped.items()}

    if strategy == "oversample":
        target_size = max(sizes.values())
    elif strategy == "undersample":
        target_size = min(sizes.values())
    elif strategy == "hybrid":
        target_size = int(np.median(list(sizes.values())))
    else:
        raise ValueError("strategy must be oversample/undersample/hybrid")

    balanced_parts = []
    for c, g in grouped.items():
        n = len(g)
        if n == target_size:
            balanced_parts.append(g)
        elif n < target_size:
            idx = rng.choice(g.index.to_numpy(), size=target_size - n, replace=True)
            balanced_parts.append(pd.concat([g, df.loc[idx]], axis=0))
        else:
            idx = rng.choice(g.index.to_numpy(), size=target_size, replace=False)
            balanced_parts.append(df.loc[idx])

    out = pd.concat(balanced_parts, axis=0, ignore_index=True)
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out

def main():
    parser = argparse.ArgumentParser(description="Data Balancing (独立脚本)")
    parser.add_argument("--input", default="DATA.xlsx", help="输入数据路径 (.xlsx/.csv)")
    parser.add_argument("--target", default="Target", help="分类目标列名")
    parser.add_argument("--strategy", choices=["oversample","undersample","hybrid"], default="oversample", help="平衡策略")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--output-dir", default="enrichment", help="输出目录，固定为 enrichment 也可覆盖")
    args = parser.parse_args()

    df = load_df(args.input)
    out_df = balance(df, args.target, args.strategy, args.seed)

    out_dir = Path(args.output_dir); ensure_dir(out_dir)
    out_path = out_dir / "data_balancing.xlsx"
    save_xlsx(out_df, str(out_path))
    print(f"[OK] Saved: {out_path.resolve()}")

if __name__ == "__main__":
    main()
