# -*- coding: utf-8 -*-
"""
S2_aStatistical Outlier Management
----------------------------------
Only: Statistical Outlier Management (IQR-based)
- 使用四分位距（IQR=Q3−Q1）检测异常值；
- 删除包含异常值的整行（任何数值列一旦判为异常，该行即删除）；
- 不生成摘要/报告，仅导出清洗后的数据。

输入:
- DATA.xlsx （与脚本同目录）

输出:
- cleaned/S2_aStatistical Outlier Management.xlsx
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ========== 基本配置 ==========
INPUT_PATH = "DATA.xlsx"
OUTPUT_DIR = Path("cleaned")
OUTPUT_FILE = OUTPUT_DIR / "S2_aStatistical Outlier Management.xlsx"  # 固定命名


# ========== 工具函数 ==========
def ensure_dir(p: Path):
    """确保输出文件夹存在"""
    p.parent.mkdir(parents=True, exist_ok=True)


def detect_outliers_iqr(num_df: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """
    基于 IQR 返回与 num_df 同形状的布尔掩码（True 表示异常值）
    仅对数值列进行计算
    """
    Q1 = num_df.quantile(0.25)
    Q3 = num_df.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - k * IQR
    upper = Q3 + k * IQR
    mask = (num_df.lt(lower)) | (num_df.gt(upper))
    return mask.fillna(False)


# ========== 主流程 ==========
def main():
    ensure_dir(OUTPUT_FILE)

    print(f"📘 读取数据：{INPUT_PATH}")
    df = pd.read_excel(INPUT_PATH)

    # 仅检测数值列
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] == 0:
        print("⚠️ 未发现数值列，跳过异常检测。原样导出。")
        df.to_excel(OUTPUT_FILE, index=False)
        print(f"✔ 已保存：{OUTPUT_FILE}")
        return

    print("🔍 执行 Statistical Outlier Management（IQR=1.5×IQR）...")
    mask = detect_outliers_iqr(num_df, k=1.5)

    # 删除含异常值的行
    rows_with_outlier = mask.any(axis=1)
    removed = int(rows_with_outlier.sum())
    cleaned_df = df.loc[~rows_with_outlier].reset_index(drop=True)

    # 保存结果
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_excel(OUTPUT_FILE, index=False)

    total = len(df)
    ratio = (removed / total * 100) if total > 0 else 0.0
    print(f"✅ 异常管理完成：删除 {removed}/{total} 行（{ratio:.2f}%）")
    print(f"✔ 清洗后数据保存至：{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
