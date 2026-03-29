# -*- coding: utf-8 -*-
"""
3_Technical Outlier Management
------------------------------
功能：
- 处理技术性异常（如空列、重复、零方差、非数值、NaN/Inf 等）
- 不涉及统计学检测（如IQR/Z-score）
- 自动保存结果到 cleaned/3_Technical Outlier Management.xlsx

输入：
- DATA.xlsx （与脚本同目录）

输出：
- cleaned/3_Technical Outlier Management.xlsx
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ========== 基本配置 ==========
INPUT_PATH = "DATA.xlsx"
OUTPUT_DIR = Path("cleaned")
OUTPUT_FILE = OUTPUT_DIR / "3_Technical Outlier Management.xlsx"


# ========== 工具函数 ==========
def ensure_dir(p: Path):
    """确保输出文件夹存在"""
    p.parent.mkdir(parents=True, exist_ok=True)


def drop_all_empty_columns(df: pd.DataFrame) -> pd.DataFrame:
    """删除全空列"""
    before = df.shape[1]
    df2 = df.dropna(axis=1, how="all")
    removed = before - df2.shape[1]
    print(f"🧹 删除空列: {removed}")
    return df2


def drop_zero_variance_columns(df: pd.DataFrame) -> pd.DataFrame:
    """删除零方差列（唯一值列）"""
    nunq = df.nunique(dropna=False)
    keep_cols = nunq[nunq > 1].index.tolist()
    removed = df.shape[1] - len(keep_cols)
    print(f"🧹 删除零方差列: {removed}")
    return df[keep_cols]


def drop_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """删除内容完全相同的列"""
    hashes = {}
    to_drop = []
    for c in df.columns:
        h = pd.util.hash_pandas_object(df[c], index=False).sum()
        if h in hashes and df[c].equals(df[hashes[h]]):
            to_drop.append(c)
        else:
            hashes[h] = c
    print(f"🧹 删除重复列: {len(to_drop)}")
    return df.drop(columns=to_drop)


def drop_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """删除完全重复的行"""
    before = df.shape[0]
    df2 = df.drop_duplicates(keep="first")
    removed = before - df2.shape[0]
    print(f"🧹 删除重复行: {removed}")
    return df2


def infer_and_convert_numeric_like(df: pd.DataFrame, min_ratio: float = 0.9) -> pd.DataFrame:
    """
    自动识别“数值外观”的对象列并转为数值
    当该列中 >=90% 的值可成功转为数值时，视为数值列
    """
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    converted = 0
    for c in obj_cols:
        coerced = pd.to_numeric(df[c].astype(str).str.strip().replace({"": np.nan}), errors="coerce")
        ratio = coerced.notna().mean()
        if ratio >= min_ratio and coerced.notna().sum() >= 10:
            df[c] = coerced
            converted += 1
    print(f"🔄 自动数值化对象列: {converted}")
    return df


def drop_rows_with_non_finite_in_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """删除包含 NaN 或 ±Inf 的行"""
    num_cols = df.select_dtypes(include=[np.number]).columns
    if len(num_cols) == 0:
        print("ℹ️ 未发现数值列，跳过非有限值检查。")
        return df
    non_finite_mask = ~np.isfinite(df[num_cols].to_numpy())
    rows_with_issue = non_finite_mask.any(axis=1)
    removed = int(rows_with_issue.sum())
    print(f"🧹 删除含 NaN / ±Inf 的行: {removed}")
    return df.loc[~rows_with_issue].reset_index(drop=True)


# ========== 主流程 ==========
def main():
    ensure_dir(OUTPUT_FILE)

    print(f"📘 读取数据: {INPUT_PATH}")
    df = pd.read_excel(INPUT_PATH)

    # 1️⃣ 列级清理
    df = drop_all_empty_columns(df)
    df = drop_zero_variance_columns(df)
    df = drop_duplicate_columns(df)

    # 2️⃣ 行级清理
    df = drop_duplicate_rows(df)

    # 3️⃣ 类型修正
    df = infer_and_convert_numeric_like(df, min_ratio=0.9)

    # 4️⃣ 删除数值列中非有限值的行
    df = drop_rows_with_non_finite_in_numeric(df)

    # 保存结果
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_excel(OUTPUT_FILE, index=False)

    print("✅ Technical Outlier Management 完成。")
    print(f"✔ 清洗后数据保存至：{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
