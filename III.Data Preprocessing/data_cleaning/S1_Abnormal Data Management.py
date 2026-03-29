# -*- coding: utf-8 -*-
"""
Abnormal Data Management (Simplified IQR version)
-------------------------------------------------
功能：
- 使用四分位距（IQR=Q3−Q1）检测异常值；
- 删除包含异常值的整行；
- 输出清洗后的数据。

输出：
- cleaned/Abnormal Data Management.xlsx
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ---------- 基本配置 ----------
INPUT_PATH = "DATA.xlsx"
OUTPUT_DIR = Path("cleaned")
OUTPUT_FILE = OUTPUT_DIR / "Abnormal Data Management.xlsx"


# ---------- 工具函数 ----------
def ensure_dir(p: Path):
    """确保输出文件夹存在"""
    p.parent.mkdir(parents=True, exist_ok=True)


def detect_outliers_iqr(df: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """返回与df同形状的布尔掩码（True表示异常值）"""
    Q1 = df.quantile(0.25)
    Q3 = df.quantile(0.75)
    IQR = Q3 - Q1
    mask = (df < (Q1 - k * IQR)) | (df > (Q3 + k * IQR))
    return mask


# ---------- 主流程 ----------
def main():
    ensure_dir(OUTPUT_FILE)

    print("📘 正在读取数据...")
    df = pd.read_excel(INPUT_PATH)
    num_df = df.select_dtypes(include=[np.number])

    print("🔍 正在检测异常值（1.5×IQR）...")
    mask = detect_outliers_iqr(num_df, k=1.5)

    # 删除包含异常值的行
    rows_with_outlier = mask.any(axis=1)
    cleaned_df = df.loc[~rows_with_outlier].reset_index(drop=True)
    removed = int(rows_with_outlier.sum())

    # 保存结果
    OUTPUT_DIR.mkdir(exist_ok=True)
    cleaned_df.to_excel(OUTPUT_FILE, index=False)

    print(f"✅ 异常值检测完成，已删除 {removed} 行。")
    print(f"✔ 清洗后数据已保存至：{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
