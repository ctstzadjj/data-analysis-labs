# 数据分析方法四次实验

四个实验分别研究 Titanic 乘客获救预测、KNN 与手写神经网络的比较、长尾图像分类和变压器油温预测。脚本按报告章节编号。仓库仅提供代码、依赖清单和运行说明。

## 运行准备

使用 Python 3.12 或更高版本，建议为每个实验创建独立虚拟环境。激活环境后，在仓库根目录安装依赖并运行下列命令。

```bash
python -m pip install -r requirements.txt
```

依赖清单给出最低版本。各节列出生成报告原始记录时使用的主要版本。将课程文件放在本地的 `data/` 子目录中，保留原文件名和行序。重复运行会覆盖同名输出，请提前备份。数据、模型、日志和预测文件均不随仓库分发。

## 实验一　Titanic 逻辑回归

在 `data/exp1/` 中放入以下文件。

- `titanic_student_train_polluted.csv`
- `titanic_student_test_polluted.csv`
- `submit_sample.txt`

```bash
python exp1_logistic.py
python exp1_validate.py
```

第一条命令清洗数据，使用 30 个特征训练批量、随机和小批量梯度下降模型。随机种子为 20261013。主要输出为 `submit_second.txt`、`training_metrics.json`、`loss_history.csv` 和 `titanic_loss_curves.png`。

第二条命令只读取训练表。用种子 901 至 905 各做一次分组五折验证，在相同划分上比较 26 维和 30 维方案。结果写入 `validation_reproduced.json`，折外概率保存于同名 NPZ 文件。

原实验环境为 Python 3.14.7、NumPy 2.5.3 和 Matplotlib 3.11.2。

## 实验二　Titanic KNN 与手写神经网络

把实验二提供的两份乘客表放入 `data/exp2/`，文件名与实验一的训练和测试 CSV 相同。若有对应的 `titanic_teacher_test_ground_truth.csv`，可放入同一目录。该文件仅含一列 `Survived`，行序须与测试表一致。

```bash
python exp2_evaluate.py
```

`exp2_models.py` 实现预处理、KNN 和全连接网络。程序先将四个邻居数和四个学习率的预测写入 `predictions_v2.csv`，此后才读取可选的测试标签。缺少标签时，程序仍会保存预测和训练记录，跳过测试指标。清洗统计、梯度检查、训练损失和计时结果保存在 `results_v2.json`。

网络初始化和批次重排的种子分别为 20261102 和 20261103。KNN 先预热，再交错计时 30 次并取中位数。原实验环境为 Python 3.12.14、NumPy 2.3.5 和 pandas 3.0.1。

## 实验三　长尾图像分类

本目录中的四个脚本用于第三版模型。将图像数据解压到 `data/exp3/`，其下应直接包含 `train/`、`test/`、`train.csv` 和 `sample_submission.csv`。图像文件名为对应的 image_id 加上 `.png`。

```bash
python exp3_download.py dino clipfp16 cliptextfp16
python exp3_extract.py dino
python exp3_extract.py clipfp16
python exp3_text.py fp16both
python exp3_train.py fp16both
```

第一步联网下载 [DINOv2](https://huggingface.co/Xenova/dinov2-base) 和 [CLIP](https://huggingface.co/Xenova/clip-vit-base-patch32) 的 ONNX 权重、配置及分词器，保存到 `v3/`。后续步骤在本地提取图像与文本特征、比较候选分类器，并生成 `v3/results_v3.json` 和 `v3/submission_v3.csv`。

若已保存同一批数据、相同行序的 `dino_features.npz`、`clipfp16_features.npz` 和 `zero_shot_fp16both.npz`，可将三者放入 `v3/` 后直接运行最后一条命令。五折验证使用种子 2026、2027 和 2028。嵌套验证外层使用 9090，内层使用 3030 至 3034。

原实验环境为 Python 3.14、NumPy 2.5.3、SciPy 1.18.1、scikit-learn 1.9.1 和 ONNX Runtime 1.32.0。复核时请记录软件版本。即使固定种子，不同计算环境下得分接近的候选模型也可能交换次序。

## 实验四　变压器油温预测

将 `train_x.npy`、`train_y.npy`、`test_x.npy` 和 `sample_submission.csv` 放入 `data/exp4/`。本实验仅使用课程文件。

```bash
python exp4_predict.py --validate
```

该命令按种子 2026 在训练集中留出 2,000 条记录，输出整体、分时段、分模式和模式切换时点的 MAE，列出图 4-1 对应的训练记录，再写出 `oil_v2.csv`。只生成预测时可省略 `--validate`，此时只需测试输入和提交模板。每个样本单独初始化温度、蓄热量和运行模式，逐行递推并保留第 73 至 168 行的结果。编号只用于对齐输出。

### 早期方案与参数估计（可选）

以下命令分别运行多尺度特征回归、残差网络集成、分模式递推和非线性参数估计。终版预测直接使用拟合后简化的固定系数，不依赖这些步骤产生的文件。

```bash
python exp4_features.py 0 4 5
python exp4_residual.py 4
python exp4_residual.py 5
python exp4_deep.py
python exp4_ensemble.py
python exp4_state.py 21 40 8 s1
python exp4_fit.py
python exp4_refine.py
```

原实验环境为 Python 3.14.7、NumPy 2.5.3 和 SciPy 1.18.1。
