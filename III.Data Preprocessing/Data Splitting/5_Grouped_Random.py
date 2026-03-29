# -*- coding: utf-8 -*-
"""
5_Grouped_Random.py  (增强版, 兼容Python 3.7+)
按分组随机划分，保证同组样本不被拆分。
支持：
- 自动读取并列出候选分组列（未提供 --group_col 时）
- 交互式输入 / 自动挑选 (--auto_pick)
"""
import argparse, json, sys
from pathlib import Path
from typing import Optional
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# ---------------- 通用路径控制 ----------------
BASE_DIR = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description="Grouped Random Split (same-group not split) [enhanced]")
ap.add_argument("--input", default="DATA.xlsx", help="输入文件（默认：脚本同级 DATA.xlsx）")
ap.add_argument("--group_col", default=None, help="分组列名（同组不拆）")
ap.add_argument("--test_size", type=float, default=0.2, help="测试集比例，默认 0.2")
ap.add_argument("--seed", type=int, default=42, help="随机种子")
ap.add_argument("--auto_pick", action="store_true", help="若未提供 group_col，自动选择一个候选分组列")
ap.add_argument("--output_root", default="Data Splitting", help="输出根目录（相对脚本目录）")
args = ap.parse_args()

input_path = Path(args.input)
if not input_path.is_absolute():
    input_path = BASE_DIR / input_path
if not input_path.exists():
    print(f"[警告] 未找到输入文件: {input_path}")
    sys.exit(0)

script_name = Path(__file__).stem
output_dir = (BASE_DIR / args.output_root / script_name).resolve()
output_dir.mkdir(parents=True, exist_ok=True)
print(f"[INFO] 输出路径: {output_dir}")

# ---------------- 工具函数 ----------------
def read_table(p: Path) -> pd.DataFrame:
    suf = p.suffix.lower()
    if suf in (".xlsx", ".xls"): return pd.read_excel(p)
    if suf == ".csv": return pd.read_csv(p)
    raise ValueError(f"不支持的文件类型: {suf}")
