📘 Model Evaluation Input Templates

这些文件用于测试与运行 1–8 号模型评估脚本。

───────────────────────────────
1️⃣ DATA.xlsx
   - 列：y_true, y_pred
   - 用途：基础单模型性能评估（脚本 1, 2, 5, 6）

2️⃣ DATA_train_test.xlsx
   - 列：y_true_train, y_pred_train, y_true_test, y_pred_test
   - 用途：过/欠拟合分析（脚本 3, 4, 5）

3️⃣ DATA_prob.xlsx
   - 列：y_true, y_pred, y_prob
   - 用途：分类任务（支持 AUC, F1 等）

4️⃣ DATA_compare.xlsx
   - 列：y_true, ml_pred, stat_pred
   - 用途：ML vs 统计模型比较（脚本 7, 8）

5️⃣ DATA_imbalanced.xlsx
   - 列：y_true, y_pred
   - 用途：不平衡分类（脚本 6）

───────────────────────────────
使用说明：
- 运行命令： python 1_Set_Goal_Performance.py --input Data_Evaluation_Templates/DATA.xlsx
- 也可以换成其他文件测试不同模块。
