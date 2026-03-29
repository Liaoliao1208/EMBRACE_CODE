# EMBRACE Code

本仓库是一个按研究流程组织的机器学习脚本仓库，覆盖数据预处理、方法选择、模型初始化、不确定性分析、模型评估、超参数优化，以及 SHAP 可解释性分析。

这个仓库的主要特点：

- 按章节拆分，便于和研究流程或清单逐项对应
- 每个脚本基本都可独立运行
- 以 `DATA.xlsx` 或模板 Excel 作为输入
- 运行结果默认输出到对应章节下的 `Data Splitting/`、`FeatureEngineering/`、`cleaned/` 等目录

## 目录结构

```text
EMBRACE code/
├─ III.Data Preprocessing/
│  ├─ data_cleaning/
│  ├─ Data Enrichment/
│  ├─ Data Splitting/
│  └─ Feature Engineering/
├─ IV.Methods Selection and Model Initialization/
│  ├─ Methods Selection/
│  └─ Model Uncertainty/
├─ V.Model Evaluation and Model Optimization/
│  ├─ Model Evaluation/
│  └─ HPO/
├─ VI.SHAP Analysis and Visualization/
└─ EMBRACE Checklist version 1.0.pdf
```

## 模块说明

### III. Data Preprocessing

用于数据清洗、扩充、拆分和特征工程。

#### `data_cleaning/`

典型脚本：

- `S1_Abnormal Data Management.py`
- `S2_Statistical Outlier Management.py`
- `S3_Technical Outlier Management.py`
- `S4 Data Correction due to Technical Limitations.py`

主要用途：

- 异常值处理
- 统计离群值管理
- 技术性异常修正

#### `Data Enrichment/`

典型脚本：

- `S1 Missing Data Management.py`
- `S2 Data Augmentation.py`
- `S3 Data Aggregation.py`
- `S4 Data Balancing.py`

主要用途：

- 缺失值处理
- 数据增强
- 数据聚合
- 样本均衡

#### `Data Splitting/`

典型脚本：

- `Training-Testing.py`
- `2_PreTraining_Validation_Testing.py`
- `3_CV_Testing.py`
- `4_Simple_Random.py`
- `5_Grouped_Random.py`
- `6_Simple_Block.py`
- `7_SubGroup_RB.py`

主要用途：

- 训练/验证/测试集划分
- 交叉验证划分
- 随机、分组、分块等拆分策略

#### `Feature Engineering/`

典型脚本：

- `1) Initial Variable(s) Exclusion.py`
- `2) Feature Importance Analysis.py`
- `3) Feature Extraction（PCA）.py`
- `4) Categorical Feature Transformation.py`
- `7) Feature Selection.py`
- `8) Feature Scaling (for X).py`
- `9) Feature Scaling (for Y).py`

主要用途：

- 初始变量筛除
- 特征重要性分析
- PCA 降维
- 类别编码
- 特征选择与缩放

### IV. Methods Selection and Model Initialization

用于模型家族比较和模型不确定性分析。

#### `Methods Selection/`

典型脚本：

- `1) ML Family — Tree-based.py`
- `2) ML Family — Neural Network.py`
- `3) ML Family — Others.py`
- `4) ML Type — Shallow ML.py`
- `5) ML Type — Deep ML.py`

主要用途：

- 比较不同模型家族
- 比较浅层模型与深度模型

#### `Model Uncertainty/`

典型脚本：

- `1_Examined_Random_Seeds.py`
- `2_Replicated_Modeling_Process.py`
- `3_Assess_Probabilistic_Predictions.py`
- `4_Bootstrap_Metrics.py`

主要用途：

- 随机种子敏感性分析
- 重复建模稳定性分析
- 概率预测评估
- Bootstrap 置信评估

### V. Model Evaluation and Model Optimization

用于模型性能评估与超参数优化。

#### `Model Evaluation/`

典型脚本：

- `1_Set_Goal_Performance.py`
- `2_Specify_Evaluation_Metrics.py`
- `3_Studied_Underfitting_Issue.py`
- `4_Studied_Overfitting_Issue.py`
- `5_Final_Evaluation_On_Test_Data.py`
- `6_Weighted_Metrics_For_Imbalanced.py`
- `7_ML_Outperformed_Statistical.py`
- `8_Statistical_Similar_or_Better_Than_ML.py`

主要用途：

- 目标性能达标检查
- 回归/分类指标输出
- 欠拟合与过拟合诊断
- 不平衡分类评估
- ML 与统计方法对比

模板说明见：

- `V.Model Evaluation and Model Optimization/Model Evaluation/Data_Evaluation_Templates/README.txt`

#### `HPO/`

典型脚本：

- `1_Grid_Search.py`
- `2_Random_Search.py`
- `3_Successive_Halving.py`
- `4_Bayesian_Optuna.py`

主要用途：

- 网格搜索
- 随机搜索
- Successive Halving
- Optuna 贝叶斯优化

常见输出包括：

- `best_model.pkl`
- `best_params.json`
- `cv_results.csv`

### VI. SHAP Analysis and Visualization

用于模型可解释性分析与可视化。

典型脚本：

- `1_SHAP_Analysis_and_Visualization.py`

主要用途：

- 基于训练好的模型计算 SHAP 值
- 输出全局特征重要性
- 生成条形图、蜂群图、瀑布图、dependence plot

默认输出目录：

- `VI.SHAP Analysis and Visualization/Data Splitting/1_SHAP_Analysis_and_Visualization/`

模板说明见：

- `VI.SHAP Analysis and Visualization/Data_SHAP_Templates/README.txt`

## 运行环境

建议使用：

- Python 3.9+
- Windows + PowerShell

常用依赖：

- `pandas`
- `numpy`
- `scikit-learn`
- `openpyxl`
- `matplotlib`
- `joblib`

部分脚本的可选依赖：

- `optuna`
- `xgboost`
- `shap`

可以先安装一个常用依赖集合：

```bash
pip install pandas numpy scikit-learn openpyxl matplotlib joblib
```

如需运行 HPO 或 SHAP 相关脚本，再补充安装：

```bash
pip install optuna shap xgboost
```

## 使用方式

### 1. 先准备输入文件

多数脚本依赖同目录下的 Excel 输入文件，例如：

- `DATA.xlsx`
- `DATA_train_test.xlsx`
- `DATA_compare.xlsx`
- `DATA_imbalanced.xlsx`

建议直接以脚本目录内现成模板为基础修改，而不是从零创建。

### 2. 建议从脚本所在目录运行

这个项目里不少脚本把输出目录写成相对路径，例如：

- `Data Splitting/<script_name>/`

因此更稳妥的方式是：

1. 先 `cd` 到对应章节目录
2. 再执行该目录下的脚本

例如：

```powershell
cd "C:\Users\TongG\Desktop\EMBRACE code\V.Model Evaluation and Model Optimization\HPO"
python .\4_Bayesian_Optuna.py --input DATA.xlsx
```

再例如：

```powershell
cd "C:\Users\TongG\Desktop\EMBRACE code\VI.SHAP Analysis and Visualization"
python .\1_SHAP_Analysis_and_Visualization.py --target Target
```

### 3. 查看输出结果

不同模块会把结果写到各自子目录，例如：

- `cleaned/`
- `enrichment/`
- `FeatureEngineering/`
- `Data Splitting/`

## 快速示例

### 模型评估

```powershell
cd "C:\Users\TongG\Desktop\EMBRACE code\V.Model Evaluation and Model Optimization\Model Evaluation"
python .\2_Specify_Evaluation_Metrics.py --input .\Data_Evaluation_Templates\DATA.xlsx
```

### 超参数优化

```powershell
cd "C:\Users\TongG\Desktop\EMBRACE code\V.Model Evaluation and Model Optimization\HPO"
python .\4_Bayesian_Optuna.py --input DATA.xlsx --model rf --n_trials 80
```

### SHAP 分析

```powershell
cd "C:\Users\TongG\Desktop\EMBRACE code\VI.SHAP Analysis and Visualization"
python .\1_SHAP_Analysis_and_Visualization.py --input .\Data_SHAP_Templates\DATA.xlsx --target Target
```

如果仓库中已有 `best_model.pkl`，SHAP 脚本会自动尝试寻找最新模型；也可以手动指定：

```powershell
python .\1_SHAP_Analysis_and_Visualization.py --model-input "..\V.Model Evaluation and Model Optimization\HPO\Data Splitting\4_Bayesian_Optuna\best_model.pkl" --target Target
```

## 输出结果说明

常见输出文件包括：

- `*.xlsx`：结构化结果表
- `*_summary.txt` 或 `README.txt`：摘要说明
- `best_model.pkl`：训练好的模型
- `best_params.json`：最优参数
- `cv_results.csv`：搜索或交叉验证结果
- `*.png`：可视化图像

SHAP 模块会额外输出：

- `global_importance.xlsx`
- `shap_values.xlsx`
- `explained_samples.xlsx`
- `global_importance_bar.png`
- `shap_summary_bar.png`
- `shap_beeswarm.png`
- `shap_waterfall_sample_0.png`

## 注意事项

- 本仓库是脚本集合，不是打包后的 Python 库。
- 不同脚本的输入列格式不完全相同，运行前要先看同目录模板文件。
- 某些脚本包含自动任务识别逻辑，会根据目标变量判断是分类还是回归。
- 部分脚本依赖额外三方库；若报 `ModuleNotFoundError`，按脚本功能补装依赖即可。
- 仓库内已有部分运行产物，不建议直接覆盖，最好先备份自己的实验结果。

## 参考文件

- `EMBRACE Checklist version 1.0.pdf`
- 各模块下的 `README.txt`
- 各模块下的 `脚本与模板文件对应关系.txt`

## 后续建议

如果准备持续维护这个项目，建议下一步补充：

- 统一的 `requirements.txt`
- 每个子模块的独立 README
- 一个总入口脚本，用于串联预处理、建模、评估和 SHAP 分析流程
