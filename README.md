# 数据分析方法四次实验

四组 Python 脚本依次处理 Titanic 逻辑回归、KNN 与手写神经网络、长尾图像分类和变压器油温预测。仓库仅含源码、依赖清单及运行说明。课程数据、教师标签、缓存、模型权重、预测文件和个人信息不随代码分发。

## 本地运行

建议在各实验的独立工作副本中创建 Python 虚拟环境，在根目录运行 `python -m pip install -r requirements.txt`。依赖清单给出可安装的起始版本。精确复核时优先采用下文的运行版本。重新运行会在当前代码目录生成结果文件。请在复跑前另存自己的旧结果。不要将 data、v3、日志、预测文件或训练产物提交到仓库。

### 1. Titanic 逻辑回归

在 `data/exp1/` 放入 `titanic_student_train_polluted.csv`、`titanic_student_test_polluted.csv` 和 `submit_sample.txt`。

```text
python exp1_logistic.py
python exp1_validate.py
```

第一个命令执行清洗、特征工程和三种梯度下降，训练打乱种子为 20261013，产生两份处理表、损失历史、损失图及第二版预测。第二个命令以 901–905 为随机种子，对照 26 维和 30 维两套固定方案。运行验证只使用训练标签。复核环境为 Python 3.14.7、NumPy 2.5.3、Matplotlib 3.11.2。

### 2. Titanic KNN 与神经网络

将实验二的两个乘客 CSV 放在 `data/exp2/`，名称与实验一相同。若文件名末尾有浏览器追加的空格与 (1)，在本地去掉该后缀。另将教师在实验二提供的评分文件 `titanic_teacher_test_ground_truth.csv` 放在同一目录。

```text
python exp2_evaluate.py
```

主程序调用 exp2_models.py，对四个邻居数和四个学习率分别计算结果，完成预测后才读取评分标签。结果保存在 results_v2.json。KNN 耗时是交错测量 30 次的中位数。网络初始化和重排种子分别为 20261102、20261103。原始环境为 Python 3.12.14、NumPy 2.3.5、pandas 3.0.1。计时会随机器负载变化。

### 3. 长尾图像分类

将学生包解压到 `data/exp3/`，该目录直接包含 train、test、train.csv 和 sample_submission.csv。以下第一步从 Hugging Face 下载 Xenova 转换的 DINOv2 和 CLIP 模型，仅供本实验使用。其余步骤在本地生成特征和预测。

```text
python exp3_download.py dino clip cliptext clipfp16 cliptextfp16
python exp3_extract.py dino
python exp3_extract.py clip
python exp3_extract.py clipfp16
python exp3_text.py fp16both
python exp3_train.py fp16both
```

已有本实验的特征缓存时，可将 dino_features.npz、clipfp16_features.npz、zero_shot_fp16both.npz 放入本地 v3 目录后直接运行最后一步。运行环境为 Python 3.14、NumPy 2.5.3、SciPy 1.18.1、scikit-learn 1.9.1、ONNX Runtime 1.32.0。分层五折使用 2026、2027、2028，嵌套验证外层使用 9090，内层依次使用 3030 至 3034。输出在 v3/results_v3.json 和 v3/submission_v3.csv。没有使用测试标签。

### 4. 油温序列预测

将 train_x.npy、train_y.npy、test_x.npy、sample_submission.csv 放在 `data/exp4/`。复核环境为 Python 3.14.7、NumPy 2.5.3、SciPy 1.18.1。

```text
python exp4_predict.py --validate
```

该命令用选定的固定参数复核 2,000 条验证记录，并输出 oil_v2.csv。省略 --validate 时只需测试输入和模板。每条记录独立递推，编号仅用来输出。模型从第 73 行开始留存 96 步油温，随机种子 2026 只用于划分训练与验证样本。

以下命令用于复查早期方案和参数拟合。若只生成终版预测，不必执行。为避免覆盖旧记录，请在独立副本中运行。

```text
python exp4_features.py 4 5
python exp4_residual.py 4
python exp4_residual.py 5
python exp4_deep.py
python exp4_ensemble.py
python exp4_state.py 21 40 8 s1
python exp4_fit.py
python exp4_refine.py
```

特征模块和三个残差网络组成早期方案。后续模型引入分模式时滞和慢变热状态。拟合脚本比较非线性参数，预测脚本使用固定并简化的系数。油温实验不调用任何外部数据。

## 成绩的解释

验证集结果用来比较候选模型。实验一与实验三的课程成绩以教师反馈为准。实验二按课上提供的标签复核。油温以全部 3,389 × 96 个位置的绝对误差平均值计分。
