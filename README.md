# CIFAR-10 图像分类与数据增强消融

使用自建三阶段 CNN 对 CIFAR-10 图像分类，对比无增强、随机裁剪、水平翻转和两者组合。将 50,000 张官方训练图分层划分为 45,000 张训练图和 5,000 张验证图，通过验证集选模，再用官方 10,000 张测试图评估。各通道按均值和标准差 0.5 归一化。

## 环境与运行

在项目目录运行以下命令。依赖为 Python 3.10、PyTorch、torchvision、NumPy 和 Matplotlib。PyTorch 与 torchvision 需使用匹配版本，比如 CPU 环境下的 1.13.1 和 0.14.1。已装好依赖时可以直接执行训练命令。

```powershell
python -m pip install -r requirements.txt
python baseline.py train --download --device cpu --threads 16
python baseline.py evaluate --split validation --device cpu --threads 16
python baseline.py evaluate --split test --device cpu --threads 16
python plot_baseline.py
```

已有官方数据时，将解压后的 `cifar-10-batches-py` 放到 `data/` 下。也可以将完整的官方 `cifar-10-python.tar.gz` 放到 `data/` 后运行带 `--download` 的训练命令，torchvision 会检查已有压缩包并解压。其他目录可用 `--data-dir` 指定。本次使用的 CIFAR-10 压缩包 MD5 为 `c58f30108f718f92721af3b95e74349a`。

训练默认使用种子 42、交叉熵、AdamW、初始学习率 0.001、权重衰减 0.0001、Dropout 0.25、批大小 128 和 30 轮余弦调度。有 CUDA 时自动使用，否则使用 CPU。`--threads` 可设置 CPU 线程数，默认 8。训练中断后，用相同训练参数和输出目录加 `--resume` 从上一完整轮继续。评估和续训应使用本项目自己生成的检查点。

完整训练前可用独立目录做短跑检查。

```powershell
python baseline.py train --smoke --epochs 2 --run-dir outputs/smoke
python baseline.py evaluate --split validation --run-dir outputs/smoke
python plot_baseline.py --split validation --run-dir outputs/smoke
```

## 输出

- `outputs/baseline/config.json`、`split.npz` 和 `history.csv` 保存训练配置、划分索引和每轮记录。
- `best.pt` 保存验证准确率最高的权重，同分取较早轮次。`last.pt` 保存续训状态。
- `validation/` 和 `test/` 下保存指标、混淆矩阵和逐图预测。图表位于绘图所用分集的 `figures/` 目录。

验证结果重载时会与所选权重的验证准确率核对。混淆矩阵行对应真实类别，列对应预测类别。单次种子实验的差值只反映该次运行。

## 学习率调优与增强消融

无增强调优比较 0.001 和 0.0005。两次各训练 30 轮，只用验证准确率选择公共配置。

```powershell
python baseline.py train --device cpu --threads 16 --lr 0.0005 --run-dir outputs/tune_lr_0p0005
python baseline.py evaluate --split validation --device cpu --threads 16 --run-dir outputs/tune_lr_0p0005
```

[ablation_config.json](ablation_config.json) 记录锁定参数和分层划分文件的 SHA256。A 组复用 `outputs/baseline`。B、C、D 分别使用 `crop`、`flip`、`crop_flip`。下面的命令以 D 组为例，B、C 只需同时替换增强模式和输出目录。

```powershell
python baseline.py train --threads 16 --device cpu --epochs 30 --batch-size 128 --seed 42 --lr 0.001 --augmentation crop_flip --run-dir outputs/augmentation_ablation/D
python baseline.py evaluate --split validation --threads 16 --device cpu --run-dir outputs/augmentation_ablation/D
```

增强只在训练时、归一化之前使用。裁剪使用四边各 4 像素零填充，随机裁回 32×32。水平翻转概率为 0.5。组合组先裁剪后翻转，相同操作在不同组使用同一随机数序列。验证集评分后再确定最终测试配置。

四组验证结束后汇总消融，再评估验证集选出的模型。

```powershell
python summarize_ablation.py --evaluate-selected
```

汇总程序先核对四组配置、划分哈希、完整训练日志和逐图验证预测，再按验证准确率选出配置。同分优先选增强操作少的组，仍同分按 A、B、C、D 的顺序选。结果保存在 `outputs/augmentation_ablation/summary.json`、`validation_comparison.csv` 和 `paired_validation_examples.png`。
