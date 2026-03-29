# -*- coding: utf-8 -*-
"""
1_SHAP_Analysis_and_Visualization.py
=========================================================
Function (Chinese):
    Perform SHAP analysis for a trained model and export
    global/local interpretation results together with plots.

Function (English):
    Run SHAP analysis for a trained model and export
    global/local interpretation tables and visualizations.
"""

import argparse
import datetime as dt
from pathlib import Path
from typing import Optional, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_NAME = "1_SHAP_Analysis_and_Visualization"
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DEFAULT_INPUT = BASE_DIR / "Data_SHAP_Templates" / "DATA.xlsx"
OUT_DIR = BASE_DIR / "Data Splitting" / SCRIPT_NAME
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT_DIR / "run_log.txt"


def now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    line = f"[{now()}] {message}"
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line)


def infer_task(y_true: pd.Series, model, task: Optional[str] = None) -> str:
    if task in {"classification", "regression"}:
        return task
    if hasattr(model, "predict_proba"):
        return "classification"
    y_no_na = y_true.dropna()
    if y_no_na.nunique() <= max(20, int(0.05 * max(len(y_no_na), 1))):
        return "classification"
    return "regression"


def load_excel(path: Path, sheet: Optional[str] = None) -> Tuple[pd.DataFrame, str]:
    data_obj = pd.read_excel(path, sheet_name=sheet)
    if isinstance(data_obj, dict):
        sheet_used = next(iter(data_obj))
        return data_obj[sheet_used], sheet_used
    return data_obj, sheet or "Sheet1"


def load_dataset(path: Path, sheet: Optional[str] = None, target: Optional[str] = None):
    df, sheet_used = load_excel(path, sheet)
    df = df.dropna(axis=0, how="all").copy()
    if df.empty:
        raise ValueError("Input data is empty after removing blank rows.")

    if target is None:
        target = df.columns[-1]
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found in the input file.")

    feature_df = df.drop(columns=[target]).copy()
    if feature_df.shape[1] == 0:
        raise ValueError("The input file must contain at least one feature column.")

    return df, feature_df, df[target].copy(), target, sheet_used


def auto_discover_model(search_root: Path) -> Optional[Path]:
    candidates = sorted(
        search_root.rglob("best_model.pkl"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def sample_rows(df: pd.DataFrame, max_rows: int, random_state: int) -> pd.DataFrame:
    if max_rows <= 0 or len(df) <= max_rows:
        return df.copy()
    return df.sample(n=max_rows, random_state=random_state).sort_index()


def build_fallback_predict_fn(model, feature_names, class_index: int):
    def predict_fn(values):
        if isinstance(values, pd.DataFrame):
            frame = values.loc[:, feature_names]
        else:
            frame = pd.DataFrame(values, columns=feature_names)

        if hasattr(model, "predict_proba"):
            prob = np.asarray(model.predict_proba(frame))
            if prob.ndim == 1:
                return prob
            safe_index = min(max(class_index, 0), prob.shape[1] - 1)
            return prob[:, safe_index]

        pred = np.asarray(model.predict(frame))
        return pred.reshape(-1)

    return predict_fn


def build_explainer(model, background_df: pd.DataFrame, class_index: int):
    import shap

    errors = []

    try:
        return shap.Explainer(model, background_df), "shap.Explainer(model, background)"
    except Exception as exc:
        errors.append(f"model+background failed: {exc}")

    try:
        return shap.Explainer(model), "shap.Explainer(model)"
    except Exception as exc:
        errors.append(f"model-only failed: {exc}")

    predict_fn = build_fallback_predict_fn(model, list(background_df.columns), class_index)
    try:
        return shap.Explainer(predict_fn, background_df), "shap.Explainer(predict_fn, background)"
    except Exception as exc:
        errors.append(f"predict_fn+background failed: {exc}")

    raise RuntimeError("Unable to initialize a SHAP explainer. " + " | ".join(errors))


def select_output_slice(explanation, feature_df: pd.DataFrame, class_index: int):
    import shap

    if isinstance(explanation, list):
        safe_index = min(max(class_index, 0), len(explanation) - 1)
        selected = explanation[safe_index]
        if isinstance(selected, shap.Explanation):
            return selected
        values = np.asarray(selected)
        base_values = np.zeros(values.shape[0]) if values.ndim >= 2 else 0.0
        return shap.Explanation(
            values=values,
            base_values=base_values,
            data=feature_df.to_numpy(),
            feature_names=list(feature_df.columns),
        )

    if isinstance(explanation, shap.Explanation):
        values = np.asarray(explanation.values)
        if values.ndim == 3:
            safe_index = min(max(class_index, 0), values.shape[-1] - 1)
            base_values = np.asarray(explanation.base_values)
            if base_values.ndim >= 2 and base_values.shape[-1] > safe_index:
                base_values = base_values[..., safe_index]
            elif base_values.ndim == 1 and base_values.shape[0] > 1 and base_values.shape[0] != values.shape[0]:
                base_values = base_values[safe_index]
            return shap.Explanation(
                values=values[..., safe_index],
                base_values=base_values,
                data=explanation.data,
                feature_names=explanation.feature_names,
            )
        return explanation

    values = np.asarray(explanation)
    if values.ndim == 3:
        safe_index = min(max(class_index, 0), values.shape[-1] - 1)
        values = values[..., safe_index]

    base_values = np.zeros(values.shape[0]) if values.ndim >= 2 else 0.0
    return shap.Explanation(
        values=values,
        base_values=base_values,
        data=feature_df.to_numpy(),
        feature_names=list(feature_df.columns),
    )


def save_png(path: Path) -> None:
    plt.gcf().savefig(path, dpi=300, bbox_inches="tight")
    plt.close("all")


def save_importance_bar(importance_df: pd.DataFrame, out_path: Path, top_n: int) -> None:
    plot_df = importance_df.head(top_n).iloc[::-1]
    height = max(4, 0.35 * len(plot_df) + 1)
    plt.figure(figsize=(10, height))
    plt.barh(plot_df["feature"], plot_df["mean_abs_shap"], color="#1f77b4")
    plt.xlabel("mean(|SHAP value|)")
    plt.ylabel("Feature")
    plt.title("SHAP Global Importance")
    plt.tight_layout()
    save_png(out_path)


def save_shap_summary_plots(explanation, feature_df: pd.DataFrame, out_dir: Path, top_n: int) -> list[str]:
    import shap

    generated = []

    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        explanation.values,
        feature_df,
        plot_type="bar",
        max_display=top_n,
        show=False,
    )
    save_png(out_dir / "shap_summary_bar.png")
    generated.append("shap_summary_bar.png")

    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        explanation.values,
        feature_df,
        max_display=top_n,
        show=False,
    )
    save_png(out_dir / "shap_beeswarm.png")
    generated.append("shap_beeswarm.png")

    return generated


def save_waterfall_plot(explanation, out_dir: Path, top_n: int, sample_index: int) -> str:
    import shap

    safe_index = min(max(sample_index, 0), len(explanation.values) - 1)
    shap.plots.waterfall(explanation[safe_index], max_display=top_n, show=False)
    filename = f"shap_waterfall_sample_{safe_index}.png"
    save_png(out_dir / filename)
    return filename


def save_dependence_plot(explanation, feature_df: pd.DataFrame, importance_df: pd.DataFrame, out_dir: Path) -> Optional[str]:
    import shap

    if importance_df.empty:
        return None

    top_feature = importance_df.iloc[0]["feature"]
    try:
        shap.dependence_plot(
            top_feature,
            explanation.values,
            feature_df,
            interaction_index=None,
            show=False,
        )
        filename = "shap_dependence_top1.png"
        save_png(out_dir / filename)
        return filename
    except Exception as exc:
        log(f"Dependence plot skipped: {exc}")
        plt.close("all")
        return None


def export_results(
    sampled_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    explanation,
    importance_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    shap_values_df = pd.DataFrame(
        explanation.values,
        columns=feature_df.columns,
        index=feature_df.index,
    )

    importance_df.to_excel(out_dir / "global_importance.xlsx", index=False)
    sampled_df.to_excel(out_dir / "explained_samples.xlsx", index=False)
    shap_values_df.to_excel(out_dir / "shap_values.xlsx", index=True)


def main():
    parser = argparse.ArgumentParser(description="Run SHAP analysis and visualization.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--sheet", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--model-input", default=None)
    parser.add_argument("--task", default=None, choices=["classification", "regression"])
    parser.add_argument("--class-index", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--background-size", type=int, default=100)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--waterfall-index", type=int, default=0)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    try:
        import shap  # noqa: F401
    except ImportError:
        raise SystemExit("SHAP is not installed. Run: pip install shap")

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        raise SystemExit(f"Input file was not found: {input_path}")

    model_path = Path(args.model_input).resolve() if args.model_input else auto_discover_model(PROJECT_ROOT)
    if model_path is None or not model_path.exists():
        raise SystemExit(
            "No trained model was found. Use --model-input to point to a best_model.pkl file."
        )

    log(f"Script started: {SCRIPT_NAME}")
    log(f"Input data: {input_path}")
    log(f"Model path: {model_path}")

    full_df, full_feature_df, y_true, target_name, sheet_used = load_dataset(
        input_path,
        sheet=args.sheet,
        target=args.target,
    )
    log(f"Loaded sheet: {sheet_used}")
    log(f"Data shape: rows={full_df.shape[0]}, cols={full_df.shape[1]}")
    log(f"Target column: {target_name}")

    model = joblib.load(model_path)
    task = infer_task(y_true, model, args.task)
    log(f"Inferred task: {task}")

    sampled_df = sample_rows(full_df, args.max_samples, args.random_state)
    sampled_feature_df = sampled_df.drop(columns=[target_name]).copy()
    background_df = sample_rows(full_feature_df, args.background_size, args.random_state)

    log(f"Explained rows: {len(sampled_feature_df)}")
    log(f"Background rows: {len(background_df)}")

    explainer, explainer_name = build_explainer(model, background_df, args.class_index)
    log(f"Explainer: {explainer_name}")

    raw_explanation = explainer(sampled_feature_df)
    explanation = select_output_slice(raw_explanation, sampled_feature_df, args.class_index)

    shap_values = np.asarray(explanation.values)
    if shap_values.ndim != 2:
        raise SystemExit(f"Unsupported SHAP value shape: {shap_values.shape}")

    importance_df = pd.DataFrame(
        {
            "feature": sampled_feature_df.columns,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    importance_df.insert(0, "rank", np.arange(1, len(importance_df) + 1))

    export_results(sampled_df, sampled_feature_df, explanation, importance_df, OUT_DIR)
    save_importance_bar(importance_df, OUT_DIR / "global_importance_bar.png", args.top_n)
    generated_plots = save_shap_summary_plots(explanation, sampled_feature_df, OUT_DIR, args.top_n)
    generated_plots.append(save_waterfall_plot(explanation, OUT_DIR, args.top_n, args.waterfall_index))
    dependence_plot = save_dependence_plot(explanation, sampled_feature_df, importance_df, OUT_DIR)
    if dependence_plot:
        generated_plots.append(dependence_plot)

    top_features = importance_df.head(min(10, len(importance_df)))
    summary_lines = [
        SCRIPT_NAME,
        f"task: {task}",
        f"input_data: {input_path}",
        f"sheet_used: {sheet_used}",
        f"model_path: {model_path}",
        f"target_column: {target_name}",
        f"explainer: {explainer_name}",
        f"explained_rows: {len(sampled_feature_df)}",
        f"background_rows: {len(background_df)}",
        "top_features:",
    ]
    for _, row in top_features.iterrows():
        summary_lines.append(f"  {int(row['rank'])}. {row['feature']} = {row['mean_abs_shap']:.6f}")

    summary_lines.append("generated_plots:")
    for item in ["global_importance_bar.png", *generated_plots]:
        summary_lines.append(f"  - {item}")

    with open(OUT_DIR / f"{SCRIPT_NAME}_summary.txt", "w", encoding="utf-8") as handle:
        handle.write("\n".join(summary_lines))

    log("SHAP analysis completed successfully.")
    log(f"Output folder: {OUT_DIR}")


if __name__ == "__main__":
    main()
