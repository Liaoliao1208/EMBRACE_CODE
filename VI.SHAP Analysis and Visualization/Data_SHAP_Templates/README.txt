SHAP Analysis Input Template

1. DATA.xlsx
   - Format: feature columns + target column.
   - Default rule: the last column is treated as the target column.
   - If your target column is not the last one, use:
     python 1_SHAP_Analysis_and_Visualization.py --target YourTargetName

2. Trained model
   - Recommended input: a fitted model file such as:
     V.Model Evaluation and Model Optimization/HPO/Data Splitting/*/best_model.pkl
   - You can pass it explicitly with:
     python 1_SHAP_Analysis_and_Visualization.py --model-input "<path-to-best_model.pkl>"
   - If --model-input is omitted, the script will scan the project and use the newest best_model.pkl.

3. Example commands
   - Default template data + auto-discovered model:
     python 1_SHAP_Analysis_and_Visualization.py
   - Explicit model + target column:
     python 1_SHAP_Analysis_and_Visualization.py --input Data_SHAP_Templates/DATA.xlsx --model-input "..\\V.Model Evaluation and Model Optimization\\HPO\\Data Splitting\\4_Bayesian_Optuna\\best_model.pkl" --target Target

4. Outputs
   - Data Splitting/1_SHAP_Analysis_and_Visualization/
   - Files include:
     global_importance.xlsx
     shap_values.xlsx
     explained_samples.xlsx
     global_importance_bar.png
     shap_summary_bar.png
     shap_beeswarm.png
     shap_waterfall_sample_0.png
     shap_dependence_top1.png
