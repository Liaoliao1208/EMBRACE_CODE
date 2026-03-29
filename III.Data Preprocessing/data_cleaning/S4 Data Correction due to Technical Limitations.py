# -*- coding: utf-8 -*-
"""
Data Correction due to Technical Limitations
--------------------------------------------
Only: Data Correction due to Technical Limitations
（不做统计学离群检测与删除，只做“技术性纠正”）

功能概要：
1) 规范空值/占位符/无穷大：NA, N/A, null, --, -, Inf, -Inf 等 -> NaN
2) 字符串规范化：去前后空格、合并多空格、修复不间断空格、Unicode 归一化(NFKC)
3) 数字格式修复：千分位分隔与小数点（1,234.56 / 1.234,56 / 1 234,56 等）
4) 单位与百分号：若整列单位一致（%, mg/L, ppm, °C），移除单位后转数值
   - 百分号按“12% -> 12.0”处理（保留原百分数语义，不缩放）
5) 自动数值化：对象列中 ≥90% 可成功转数值则整列转换
6) 数值列中 ±Inf 纠正为 NaN

输入:
- DATA.xlsx （与脚本同目录）

输出:
- cleaned/Data Correction due to Technical Limitations.xlsx
"""

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd


# ========= 基本配置 =========
INPUT_PATH = "DATA.xlsx"
OUTPUT_DIR = Path("cleaned")
SCRIPT_NAME = Path(__file__).stem  # 与脚本名一致
OUTPUT_FILE = OUTPUT_DIR / f"{SCRIPT_NAME}.xlsx"


# ========= 工具函数 =========
def ensure_dir(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)


def normalize_string_cell(x: object) -> object:
    """对单元格做字符串规范化：Unicode NFKC、去前后空格、合并多空格、修复NBSP。"""
    if not isinstance(x, str):
        return x
    s = x.replace("\u00A0", " ")  # NBSP -> space
    s = unicodedata.normalize("NFKC", s)  # 统一全角/半角等
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def standardize_missing_tokens(series: pd.Series) -> pd.Series:
    """将常见占位符统一为 NaN（大小写不敏感）。"""
    if series.dtype == object:
        s = series.astype(str)
        s = s.replace({"nan": np.nan}, regex=False)  # 先清理字面"nan"
        tokens = {
            "": np.nan, "na": np.nan, "n/a": np.nan, "null": np.nan, "none": np.nan,
            "--": np.nan, "-": np.nan, "missing": np.nan, "not available": np.nan
        }
        # 大小写不敏感匹配
        s_lower = s.str.lower()
        mask = s_lower.isin(tokens.keys())
        s = s.mask(mask, np.nan)
        # 处理 'inf', '+inf', '-inf'
        s_lower = s_lower.where(~s_lower.isin(["inf", "+inf", "infinity"]), other="inf")
        s_lower = s_lower.where(~s_lower.isin(["-inf", "−inf"]), other="-inf")
        s = s.mask(s_lower.isin(["inf", "+inf", "infinity", "-inf"]), np.nan)
        return s.where(~s.isna(), np.nan)
    return series


def detect_and_strip_unit_series(s: pd.Series, unit_candidates=None):
    """
    若整列单位一致（或大多数一致），则移除单位并返回(纯文本数字, 单位或None)。
    仅进行移除，不做单位换算。
    """
    if unit_candidates is None:
        unit_candidates = ["%", "mg/L", "ppm", "°C"]

    # 仅对象列考虑单位
    if s.dtype != object:
        return s, None

    vals = s.dropna().astype(str)
    if vals.empty:
        return s, None

    # 匹配模式：数字 + 可选空格 + 单位
    # 允许小数点或逗号
    unit_pat = "|".join(map(re.escape, unit_candidates))
    pat = re.compile(rf"^\s*[-+]?\d[\d\s.,]*\s*(?:{unit_pat})\s*$")

    matched = vals[vals.str.match(pat)]
    if matched.empty:
        return s, None

    # 提取末尾单位
    unit_extract = re.compile(rf"({unit_pat})\s*$")
    units = matched.str.extract(unit_extract, expand=False).dropna()
    if units.empty:
        return s, None

    # 若单位基本一致（≥90%一致）
    top_unit = units.value_counts().idxtop()
    if (units.eq(top_unit).mean() >= 0.90):
        # 去除尾部单位
        stripped = s.astype(str).str.replace(rf"\s*{re.escape(top_unit)}\s*$", "", regex=True)
        return stripped, top_unit
    return s, None


def fix_numeric_format_cell(val: object) -> object:
    """
    修复常见数字格式：
    - 欧式小数：1.234,56 -> 1234.56
    - 空格千分位：1 234,56 / 1 234.56 -> 1234.56
    - 逗号千分位：1,234.56 -> 1234.56
    - 简单小数：1234,56 -> 1234.56
    """
    if not isinstance(val, str):
        return val
    s = val.strip()
    if s == "":
        return s

    # 移除空格千分位
    s = re.sub(r"(?<=\d)\s+(?=\d)", "", s)

    # 典型欧式：1.234,56 -> 1234,56（先去掉点的千分位，再替换逗号为点）
    if re.match(r"^-?\d{1,3}(\.\d{3})+,\d+$", s):
        s = s.replace(".", "")
        s = s.replace(",", ".")
        return s

    # 典型美式：1,234.56 -> 1234.56（去掉逗号千分位）
    if re.match(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$", s):
        s = s.replace(",", "")
        return s

    # 只有逗号作为小数点：1234,56 -> 1234.56
    if re.match(r"^-?\d+,\d+$", s):
        s = s.replace(",", ".")
        return s

    return s


def convert_numeric_like_column(s: pd.Series, min_ratio: float = 0.90) -> pd.Series:
    """
    尝试将“数值外观”的对象列转为数值。
    - 先尝试剥离单位（若一致）
    - 修复数字格式
    - to_numeric(errors='coerce')
    - 若可成功转为数值的比例 >= min_ratio 且样本>=10，则整列转换
    """
    if s.dtype != object:
        return s

    s_norm = s.astype(str).map(fix_numeric_format_cell)

    # 单位检测与移除
    s_unit_stripped, unit = detect_and_strip_unit_series(s_norm)

    # 百分号特殊处理：若整列单位是 %
    if unit == "%":
        # 直接移除 %，保持“12% -> 12.0”的尺度（不除以100）
        s_norm2 = s_unit_stripped
    else:
        s_norm2 = s_unit_stripped

    # 转为数值（无法解析为 NaN）
    coerced = pd.to_numeric(s_norm2, errors="coerce")

    ok_ratio = coerced.notna().mean()
    if ok_ratio >= min_ratio and coerced.notna().sum() >= 10:
        return coerced
    return s  # 保留原状


def coerce_inf_to_nan(df: pd.DataFrame) -> pd.DataFrame:
    """数值列中的 ±Inf / 非有限值 -> NaN（不删除样本）。"""
    num_cols = df.select_dtypes(include=[np.number]).columns
    if len(num_cols) == 0:
        return df
    arr = df[num_cols].to_numpy()
    arr[~np.isfinite(arr)] = np.nan
    df[num_cols] = arr
    return df


# ========= 主流程 =========
def main():
    ensure_dir(OUTPUT_FILE)

    print(f"📘 读取数据: {INPUT_PATH}")
    df = pd.read_excel(INPUT_PATH)

    # 1) 字符串规范化 + 占位符标准化
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(normalize_string_cell)
            df[c] = standardize_missing_tokens(df[c])

    # 2) 尝试数值化（含单位剥离与格式修复）
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
    converted_cnt = 0
    for c in obj_cols:
        new_col = convert_numeric_like_column(df[c], min_ratio=0.90)
        if not new_col.equals(df[c]):
            df[c] = new_col
            converted_cnt += 1
    print(f"🔄 自动数值化对象列：{converted_cnt}")

    # 3) 数值列中的 ±Inf / 非有限值 纠正为 NaN（不删除行）
    df = coerce_inf_to_nan(df)

    # 4) 保存结果（与脚本名一致）
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_excel(OUTPUT_FILE, index=False)
    print("✅ Data Correction due to Technical Limitations 完成。")
    print(f"✔ 结果已保存：{OUTPUT_FILE}")


if __name__ == "__main__":
    main()
