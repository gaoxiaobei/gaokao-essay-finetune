# 高考议论文写作大模型微调

基于 GLM-4-9B + LoRA 微调高考议论文写作模型，使其掌握结构化的逻辑论证能力。

## 功能

- 使用 4-bit 量化 + LoRA 进行参数高效微调
- 训练模型掌握五段论证逻辑结构（概念阐释 → 辩证关系 → 条件分析 → 转化分析 → 现实意义）
- 仅使用高质量范文（一类文）进行训练，避免低质量样本污染
- 支持基座模型与微调模型的对比生成

## 使用方法

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

要求：Python >= 3.12, CUDA >= 12.8, GPU 显存 >= 16GB

### 2. 准备数据

准备 `essays.csv`，包含以下列：`题目`、`评级`、`分数`、`文章`、`评语`

### 3. 训练模型

```bash
python train.py
```

模型权重保存至 `./lora_train_glm4_0414/`

### 4. 测试生成

```bash
python generate.py
```

输出基座模型和微调模型的对比结果

## 主要参数

### 训练参数 (train.py)

| 参数 | 默认值 | 说明 |
|-----|-------|------|
| `num_train_epochs` | 3 | 训练轮数 |
| `per_device_train_batch_size` | 4 | 每设备批次大小 |
| `gradient_accumulation_steps` | 4 | 梯度累积步数（等效 batch=16） |
| `learning_rate` | 2e-5 | 学习率 |
| `max_seq_length` | 1024 | 最大序列长度 |

### LoRA 参数

| 参数 | 默认值 | 说明 |
|-----|-------|------|
| `r` | 8 | LoRA 秩（增大可提升表达力但增加显存） |
| `lora_alpha` | 16 | LoRA 缩放系数（通常为 r×2） |
| `lora_dropout` | 0.1 | Dropout 比例 |

### 显存占用

- 基座模型 (4-bit): ~5GB
- LoRA 参数: ~2GB  
- 梯度与优化器: ~5-8GB
- **总计**: ~12-15GB (batch_size=4)

## 许可证

本项目仅供学习研究使用。

## 致谢

https://github.com/huangxiaoye6/LLM-tuning

---
