# VRSR 新框架：训练、续训、预训练与测试指令

本文件只使用新框架的模块入口：`python -m main.<入口>`。运行前先进入 `src` 目录：

```bash
cd /media/liangshubo/data/liangshubo/project/VRSR/src
```

将下面的尖括号内容替换为实际值，例如 `<DATASET>`、`<MODEL>`、`<EXPERIMENT_DIR>` 和 `<RUN_NAME>`。实验目录名不含 `experiment/` 前缀，例如 `[SPAN-PRE]-[DIV2K_4X_RGB]-[2026-08-13-11-37]`。

## 五种模式与权重文件

| 模式 | 关键参数 | 加载文件 | 结果位置 |
| --- | --- | --- | --- |
| 重新训练 | `--resume -2` | 不加载 | 新建实验目录 |
| 继续训练 | `--resume -1 --resload_path <EXPERIMENT_DIR>` | `model/<model>_latest.pt` | 原实验目录 |
| 加载预训练训练 | `--resume 0 --pre_train <EXPERIMENT_DIR>` | `model/<model>_best.pt` | 新建实验目录 |
| 测试最佳模型 | `--resume 0 --pre_train <EXPERIMENT_DIR> --test_only` | `model/<model>_best.pt` | 原实验的 `Evluation/` |
| 测试最后模型 | `--resume -3 --pre_train <EXPERIMENT_DIR> --test_only` | `model/<model>_latest.pt` | 原实验的 `Evluation/` |

`--resume -1` 是真正的断点继续：同时恢复最新模型、优化器和训练日志。`--resume 0` 是加载最佳权重后开始一轮新的训练。GPU 由命令前的 `CUDA_VISIBLE_DEVICES=0` 控制，可替换为其他 GPU 编号。

## 1. 去噪

入口：`main.main_denoise`。以下以单模型、单损失的灰度/普通图像去噪为模板。

### 重新训练

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_denoise --model <DENOISE_MODEL> --resume -2 --data_train <DENOISE_DATASET> --data_test <DENOISE_DATASET> --loss 1*L1 --lr 1e-4 --epochs 100 --batch_size 8 --patch_size 128 --print_every 100 --argument_scale 1 --rgb_range 1 --ressave_path <DENOISE_RUN>
```

### 继续训练

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_denoise --model <DENOISE_MODEL> --resume -1 --data_train <DENOISE_DATASET> --data_test <DENOISE_DATASET> --loss 1*L1 --lr 1e-4 --epochs 100 --batch_size 8 --patch_size 128 --print_every 100 --argument_scale 1 --rgb_range 1 --resload_path <EXPERIMENT_DIR>
```

### 加载预训练模型训练

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_denoise --model <DENOISE_MODEL> --resume 0 --data_train <DENOISE_DATASET> --data_test <DENOISE_DATASET> --loss 1*L1 --lr 1e-4 --epochs 100 --batch_size 8 --patch_size 128 --print_every 100 --argument_scale 1 --rgb_range 1 --pre_train <PRETRAIN_EXPERIMENT_DIR> --ressave_path <DENOISE_FINETUNE_RUN>
```

### 测试最佳模型

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_denoise --model <DENOISE_MODEL> --resume 0 --data_train <DENOISE_DATASET> --data_test <TEST_DATASET> --rgb_range 1 --pre_train <EXPERIMENT_DIR> --test_only
```

### 测试最后模型

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_denoise --model <DENOISE_MODEL> --resume -3 --data_train <DENOISE_DATASET> --data_test <TEST_DATASET> --rgb_range 1 --pre_train <EXPERIMENT_DIR> --test_only
```

## 2. 分类

入口：`main.main_class`。`--num_class` 必须与数据标签类别数一致；分类通常采用固定输入尺寸，因此这里使用 `--resize_traindata`。

### 重新训练

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_class --model <CLASS_MODEL> --resume -2 --data_train <CLASS_DATASET> --data_test <CLASS_DATASET> --loss 1*CrossEntropy --lr 1e-4 --epochs 100 --batch_size 32 --resize_traindata 224 --print_every 100 --argument_scale 1 --rgb_range 1 --num_class <NUM_CLASS> --ressave_path <CLASS_RUN>
```

### 继续训练

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_class --model <CLASS_MODEL> --resume -1 --data_train <CLASS_DATASET> --data_test <CLASS_DATASET> --loss 1*CrossEntropy --lr 1e-4 --epochs 100 --batch_size 32 --resize_traindata 224 --print_every 100 --argument_scale 1 --rgb_range 1 --num_class <NUM_CLASS> --resload_path <EXPERIMENT_DIR>
```

### 加载预训练模型训练

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_class --model <CLASS_MODEL> --resume 0 --data_train <CLASS_DATASET> --data_test <CLASS_DATASET> --loss 1*CrossEntropy --lr 1e-4 --epochs 100 --batch_size 32 --resize_traindata 224 --print_every 100 --argument_scale 1 --rgb_range 1 --num_class <NUM_CLASS> --pre_train <PRETRAIN_EXPERIMENT_DIR> --ressave_path <CLASS_FINETUNE_RUN>
```

### 测试最佳模型

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_class --model <CLASS_MODEL> --resume 0 --data_train <CLASS_DATASET> --data_test <TEST_DATASET> --resize_traindata 224 --rgb_range 1 --num_class <NUM_CLASS> --pre_train <EXPERIMENT_DIR> --test_only
```

### 测试最后模型

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_class --model <CLASS_MODEL> --resume -3 --data_train <CLASS_DATASET> --data_test <TEST_DATASET> --resize_traindata 224 --rgb_range 1 --num_class <NUM_CLASS> --pre_train <EXPERIMENT_DIR> --test_only
```

## 3. 语义分割

入口：`main.main_semantic_segment`。基础二分类/多分类模板使用 `CrossEntropy`；可按任务替换为 `1*CrossEntropy+1*Dice` 或其他已注册损失。

### 重新训练

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_semantic_segment --model <SEG_MODEL> --resume -2 --data_train <SEG_DATASET> --data_test <SEG_DATASET> --loss 1*CrossEntropy --lr 1e-4 --epochs 150 --batch_size 16 --resize_traindata 448 --print_every 100 --argument_scale 1 --rgb_range 1 --num_class <NUM_CLASS> --ressave_path <SEG_RUN>
```

### 继续训练

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_semantic_segment --model <SEG_MODEL> --resume -1 --data_train <SEG_DATASET> --data_test <SEG_DATASET> --loss 1*CrossEntropy --lr 1e-4 --epochs 150 --batch_size 16 --resize_traindata 448 --print_every 100 --argument_scale 1 --rgb_range 1 --num_class <NUM_CLASS> --resload_path <EXPERIMENT_DIR>
```

### 加载预训练模型训练

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_semantic_segment --model <SEG_MODEL> --resume 0 --data_train <SEG_DATASET> --data_test <SEG_DATASET> --loss 1*CrossEntropy --lr 1e-4 --epochs 150 --batch_size 16 --resize_traindata 448 --print_every 100 --argument_scale 1 --rgb_range 1 --num_class <NUM_CLASS> --pre_train <PRETRAIN_EXPERIMENT_DIR> --ressave_path <SEG_FINETUNE_RUN>
```

### 测试最佳模型

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_semantic_segment --model <SEG_MODEL> --resume 0 --data_train <SEG_DATASET> --data_test <TEST_DATASET> --resize_traindata 448 --rgb_range 1 --num_class <NUM_CLASS> --pre_train <EXPERIMENT_DIR> --test_only
```

### 测试最后模型

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_semantic_segment --model <SEG_MODEL> --resume -3 --data_train <SEG_DATASET> --data_test <TEST_DATASET> --resize_traindata 448 --rgb_range 1 --num_class <NUM_CLASS> --pre_train <EXPERIMENT_DIR> --test_only
```

## 4. RGB ×4 超分辨率

入口：`main.main_sr`。这是当前 `span_rgb`、`DIV2K_4X_RGB` 和 `LIDC_VR_Data` 使用的 RGB 超分流程；`--scale 4` 必须与 LR/HR 的实际倍率一致。

### 重新训练

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_sr --model span_rgb --resume -2 --data_train <SR_DATASET> --data_test <SR_DATASET> --loss 1*L1 --lr 1e-4 --epochs 300 --batch_size 64 --patch_size 128 --print_every 100 --argument_scale 2 --rgb_range 1 --scale 4 --ressave_path <SR_RUN>
```

### 继续训练

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_sr --model span_rgb --resume -1 --data_train <SR_DATASET> --data_test <SR_DATASET> --loss 1*L1 --lr 1e-4 --epochs 300 --batch_size 64 --patch_size 128 --print_every 100 --argument_scale 2 --rgb_range 1 --scale 4 --resload_path <EXPERIMENT_DIR>
```

### 加载预训练模型训练

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_sr --model span_rgb --resume 0 --data_train <SR_DATASET> --data_test <SR_DATASET> --loss 1*L1 --lr 1e-4 --epochs 300 --batch_size 64 --patch_size 128 --print_every 100 --argument_scale 2 --rgb_range 1 --scale 4 --pre_train <PRETRAIN_EXPERIMENT_DIR> --ressave_path <SR_FINETUNE_RUN>
```

### 测试最佳模型

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_sr --model span_rgb --resume 0 --data_train <SR_DATASET> --data_test <TEST_DATASET> --rgb_range 1 --scale 4 --pre_train <EXPERIMENT_DIR> --test_only
```

### 测试最后模型

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_sr --model span_rgb --resume -3 --data_train <SR_DATASET> --data_test <TEST_DATASET> --rgb_range 1 --scale 4 --pre_train <EXPERIMENT_DIR> --test_only
```

## 5. RGB ×4 超分辨率 GAN

入口：`main.main_sr_gan`。生成器 G 使用 `--model span_rgb`，判别器 D 使用 `--model2 discriminator_rgb`。G 的 `--loss` 是重建损失，D 的 `--loss2` 必须使用 `1*CE`。训练时 G 同时优化重建损失与 `--gan_weight` 控制的对抗损失；D 只在训练时使用，测试、评估和部署只使用 G。

建议先完成普通 RGB SR 监督训练，再从该 G 权重开始 GAN 微调。`--pre_train2 .` 是预期配置：它表示没有 D 权重，D 将随机初始化，不是错误。

启用 `--ema` 后，每次 G 更新都会维护 EMA-G；测试、评估、best 指标和 `model_ema_best.pt` 均使用 EMA-G。EMA 权重文件为 `model/model_ema_latest.pt`、`model/model_ema_best.pt`。

### 从监督 G 权重开始 GAN 微调（推荐）

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_sr_gan \
  --model span_rgb \
  --model2 discriminator_rgb \
  --resume 0 \
  --data_train LIDC_VR_Data \
  --data_test LIDC_VR_Data \
  --loss '1*CharbonnierLoss+0.05*YGradientLoss+0.02*YWaveletHighFrequencyLoss' \
  --loss2 '1*CE' \
  --lr 1e-5 \
  --lr2 1e-4 \
  --gan_weight 0.001 \
  --ema \
  --ema_decay 0.999 \
  --epochs 200 \
  --batch_size 8 \
  --patch_size 64 \
  --print_every 50 \
  --argument_scale 4 \
  --rgb_range 1 \
  --scale 4 \
  --pre_train <SUPERVISED_SR_EXPERIMENT_DIR> \
  --pre_train2 . \
  --ressave_path <SR_GAN_RUN>
```

对于 48GB 显存，`batch_size=8`、`patch_size=64` 是经过当前 `SPAN + discriminator_rgb` G/D 单步验证的起点。确认训练稳定、无明显伪纹理后，可把 `--gan_weight` 从 `0.001` 调整至 `0.003` 或 `0.005`。

### 从零训练 G 和 D

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_sr_gan --model span_rgb --model2 discriminator_rgb --resume -2 --data_train <SR_DATASET> --data_test <SR_DATASET> --loss '1*CharbonnierLoss+0.05*YGradientLoss+0.02*YWaveletHighFrequencyLoss' --loss2 '1*CE' --lr 1e-4 --lr2 1e-4 --gan_weight 0.001 --ema --ema_decay 0.999 --epochs 200 --batch_size 8 --patch_size 64 --print_every 50 --argument_scale 4 --rgb_range 1 --scale 4 --ressave_path <SR_GAN_RUN>
```

### 继续训练 GAN（恢复 G、D、两个优化器和 EMA-G）

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_sr_gan --model span_rgb --model2 discriminator_rgb --resume -1 --resload_path <SR_GAN_EXPERIMENT_DIR> --data_train <SR_DATASET> --data_test <SR_DATASET> --loss '1*CharbonnierLoss+0.05*YGradientLoss+0.02*YWaveletHighFrequencyLoss' --loss2 '1*CE' --lr 1e-5 --lr2 1e-4 --gan_weight 0.001 --ema --ema_decay 0.999 --epochs 200 --batch_size 8 --patch_size 64 --print_every 50 --argument_scale 4 --rgb_range 1 --scale 4
```

若旧 GAN 实验没有 `model_ema_latest.pt`，命令仍可运行：EMA-G 会由当前普通 G 初始化，并在日志中提示。

### 使用 EMA-G 测试最佳模型（推荐）

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_sr_gan --model span_rgb --model2 discriminator_rgb --resume 0 --data_train <SR_DATASET> --data_test <TEST_DATASET> --rgb_range 1 --scale 4 --pre_train <SR_GAN_EXPERIMENT_DIR> --pre_train2 . --ema --ema_decay 0.999 --test_only
```

优先加载 `model_ema_best.pt`；若不存在则尝试 `model_ema_latest.pt`；两者都不存在时，会提示并回退到普通 `model_best.pt` 参数，不会中断评估。

### 使用普通 G 测试最佳模型

```bash
CUDA_VISIBLE_DEVICES=0 python -m main.main_sr_gan --model span_rgb --model2 discriminator_rgb --resume 0 --data_train <SR_DATASET> --data_test <TEST_DATASET> --rgb_range 1 --scale 4 --pre_train <SR_GAN_EXPERIMENT_DIR> --pre_train2 . --test_only
```

不添加 `--ema` 时，无论实验目录是否存在 EMA 权重，都只使用普通 `model_best.pt`。

## 使用前检查

- 数据集名称必须已登记到 `data/dataset.json`，并且训练集/测试集的 `.txt` 配对文件存在。
- `--model` 必须能被 `model.Model` 动态找到，且新旧权重的模型结构必须完全一致。
- `--pre_train` 与 `--resload_path` 均填写实验目录名称，不填写 `experiment/` 前缀。
- 新训练或微调请设置新的 `--ressave_path`，避免覆盖已有实验。
- 超分训练的 `patch_size` 是 LR patch；HR 标签尺寸自动为 `patch_size × scale`。
- GAN 超分训练中，`model` 是生成器 G，`model2` 是判别器 D；`lr` 与 `lr2` 分别控制二者学习率。
- 需要使用 EMA 测试、评估或断点续训时，命令必须继续携带 `--ema`；否则会使用普通 G 权重。
