# -*- coding: utf-8 -*-
"""
6_Simple_Block.py  (增强版, 兼容 Python 3.7+)
按排序列分块（时间序列/顺序划分）：
- 若未提供 --order_col：自动读取数据并列出候选排序列；
  * 交互式终端下会提示输入列名；
  * 非交互式则打印候选并友好退出。
- 支持 --auto_pick 自动挑选最可能的排序列（优先日期/时间列）。

默认读取：脚本同级 DATA.xlsx（可用 --input 覆盖；支持 .xlsx/.xls/.csv）
输出目录：脚本同级 Data Splitting/6_Simple_Block/
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, List, Tuple

import pandas as pd


# ---------------- 通用路径与参数 ----------------
BASE_DIR = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description="Simple Block (order-based) Split [enhanced]")
ap.add_argument("--input", default="DATA.xlsx", help="输入文件（默认：脚本同级 DATA.xlsx）")
ap.add_argument("--order_col", default=None, help="排序列（通常为时间/序号）")
ap.add_argument("--mode", choices=["tt", "tvt"], default="tt", help="tt: train/test；tvt: train/val/test")
ap.add_argument("--train_frac", type=float, default=0.7)
ap.add_argument("--val_frac", type=float, default=0.0)
ap.add_argument("--test_frac", type=float, default=0.3)
ap.add_argument("--ascending", action="store_true", help="升序（默认降序）")
ap.add_argument("--auto_pick", action="store_true", help="缺少 --order_col 时自动挑选最可能的排序列")
ap.add_argument("--output_root", default="Data Splitting", help="输出根目录（相对脚本目录）")
args = ap.parse_args()

# 校验比例
if args.mode == "tt":
    assert abs(args.train_frac + args.test_frac - 1.0) < 1e-6, "train_frac + test_frac 必须 = 1"
else:
    assert abs(args.train_frac + args.val_frac + args.test_frac - 1.0) < 1e-6, "train+val+test 必须 = 1"

# 解析输入/输出路径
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
    if suf in (".xlsx", ".xls"):
        return pd.read_excel(p)
    if suf == ".csv":
        return pd.read_csv(p)
    raise ValueError(f"不支持的文件类型: {suf}")


def _datetime_score(series: pd.Series) -> float:
    """可解析为日期时间的比例（越高越像时间列）"""
    try:
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
        return float(parsed.notna().mean())
    except Exception:
        return 0.0


def _name_score(colname: str) -> int:
    """名字命中关键词评分"""
    name = colname.lower()
    keywords = ["time", "date", "timestamp", "ts", "dt", "datetime", "created", "updated", "index", "order", "seq"]
    score = 0
    for kw in keywords:
        if kw in name:
            score += 1
    return score


def _monotonic_score(series: pd.Series) -> float:
    """单调性评分（升/降单调比例）。仅对数值或可解析为 datetime 的列有效。"""
    s = series
    # 尝试转成 datetime 或数值
    parsed_dt = pd.to_datetime(s, errors="coerce", utc=True)
    if parsed_dt.notna().mean() > 0.8:
        s = parsed_dt.view("int64")  # 用时间戳整数评估单调性
    else:
        try:
            s = pd.to_numeric(s, errors="coerce")
        except Exception:
            return 0.0

    s = s.dropna().values
    if len(s) < 3:
        return 0.0
    inc = sum(s[i] <= s[i + 1] for i in range(len(s) - 1)) / (len(s) - 1)
    dec = sum(s[i] >= s[i + 1] for i in range(len(s) - 1)) / (len(s) - 1)
    return float(max(inc, dec))


def suggest_order_columns(df: pd.DataFrame, top_k: int = 8) -> Tuple[List[str], List[str]]:
    """
    生成排序列候选（带启发式打分）：
    - 日期时间可解析度（最高权重）
    - 列名关键词命中
    - 单调性（次高权重）
    返回：候选列列表（按分数降序，最多 top_k），以及所有列名列表
    """
    all_cols = df.columns.tolist()
    scores = []
    for c in all_cols:
        dt_score = _datetime_score(df[c])           # 0 ~ 1
        name_score = _name_score(c) * 0.2           # 每命中一个关键词 +0.2
        mono_score = _monotonic_score(df[c]) * 0.6  # 0 ~ 0.6
        total = dt_score * 1.2 + mono_score + name_score  # 日期权重最高
        scores.append((c, total, dt_score, mono_score, name_score))

    # 过滤掉全空或全相同的列
    valid = []
    for c, total, dt_s, mono_s, name_s in scores:
        nunique = df[c].nunique(dropna=False)
        if nunique <= 1:
            continue
        valid.append((c, total, dt_s, mono_s, name_s))

    valid.sort(key=lambda x: x[1], reverse=True)
    candidates = [v[0] for v in valid[:top_k]]
    return candidates, all_cols


def pick_best_order_col(df: pd.DataFrame) -> Optional[str]:
    """自动挑选一个最可能的排序列（候选列表第一名）"""
    cands, _ = suggest_order_columns(df, top_k=1)
    return cands[0] if cands else None


def _sort_values_safe(df: pd.DataFrame, col: str, ascending: bool) -> pd.DataFrame:
    """按列安全排序：若能解析为 datetime 则按 datetime 排，否则用原值排序。"""
    try:
        parsed = pd.to_datetime(df[col], errors="coerce", utc=True)
        if parsed.notna().any():
            df = df.copy()
            df["_@@_parsed_dt"] = parsed
            df = df.sort_values(by="_@@_parsed_dt", ascending=ascending, kind="mergesort")
            return df.drop(columns=["_@@_parsed_dt"])
    except Exception:
        pass
    # 兜底：原值排序
    return df.sort_values(by=col, ascending=ascending, kind="mergesort")


# ---------------- 读取数据 ----------------
df = read_table(input_path)

# ---------------- 获取/确定 order_col ----------------
order_col = args.order_col

if order_col is None or str(order_col).strip() == "":
    cands, all_cols = suggest_order_columns(df)
    print("\n[提示] 需要提供排序列名 --order_col（通常为时间/序号）")
    print(f"[信息] 数据列名（共 {len(all_cols)} 列）：{all_cols}")
    if cands:
        print(f"[建议] 候选排序列（最多 8 个，按启发式评分降序）：{cands}")
    else:
        print("[建议] 暂无明显候选列；建议选择时间/日期或单调递增的编号列。")

    if args.auto_pick:
        auto_col = pick_best_order_col(df)
        if auto_col:
            order_col = auto_col
            print(f"[INFO] --auto_pick 自动选择排序列: {order_col}")
        else:
            print("[INFO] --auto_pick 未找到合适排序列。")

    if (order_col is None or str(order_col).strip() == "") and sys.stdin.isatty():
        try:
            user_in = input("\n请输入排序列名 (--order_col): ").strip()
            if user_in:
                order_col = user_in
        except EOFError:
            pass

    if order_col is None or str(order_col).strip() == "":
        print("\n[退出] 未提供 --order_col，且无法自动/交互获得。请重试，例如：")
        print("  python 6_Simple_Block.py --order_col Timestamp")
        print("  python 6_Simple_Block.py --auto_pick")
        sys.exit(0)

# 校验列存在
if order_col not in df.columns:
    print(f"[警告] 数据中不存在排序列：{order_col}")
    print(f"[信息] 可用列：{df.columns.tolist()}")
    sys.exit(0)

# ---------------- 排序与分块 ----------------
df_sorted = _sort_values_safe(df, order_col, ascending=args.ascending).reset_index(drop=True)
n = len(df_sorted)

if args.mode == "tt":
    cut = int(n * args.train_frac + 0.5)
    train_df = df_sorted.iloc[:cut]
    test_df = df_sorted.iloc[cut:]
    train_df.to_csv(output_dir / "train.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    summary = {
        "method": "Simple Block (TT)",
        "input": str(input_path),
        "rows_total": n,
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "order_col": order_col,
        "ascending": bool(args.ascending),
    }
else:
    c1 = int(n * args.train_frac + 0.5)
    c2 = c1 + int(n * args.val_frac + 0.5)
    train_df = df_sorted.iloc[:c1]
    val_df = df_sorted.iloc[c1:c2]
    test_df = df_sorted.iloc[c2:]
    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    summary = {
        "method": "Simple Block (TVT)",
        "input": str(input_path),
        "rows_total": n,
        "rows_train": int(len(train_df)),
        "rows_val": int(len(val_df)),
        "rows_test": int(len(test_df)),
        "order_col": order_col,
        "ascending": bool(args.ascending),
    }

json.dump(summary, open(output_dir / "summary.json", "w"), indent=2, ensure_ascii=False)
print(f"\n[OK] Saved to: {output_dir}")
if args.mode == "tt":
    print(f"[INFO] 训练: {len(train_df)} 行 | 测试: {len(test_df)} 行 | 排序列: {order_col} | 升序: {bool(args.ascending)}")
else:
    print(f"[INFO] 训练: {len(train_df)} 行 | 验证: {len(val_df)} 行 | 测试: {len(test_df)} 行 | 排序列: {order_col} | 升序: {bool(args.ascending)}")
