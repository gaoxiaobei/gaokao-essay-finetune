# LLM-tuning

面向中文议论文结构化写作的微调实验仓库。核心脚本基于 GLM-4-9B-0414，使用 4-bit 量化 + LoRA（即 QLoRA）进行训练，并提供基座模型与微调模型的生成对比。

> 说明：三个 Notebook 分别覆盖 **全量微调 / LoRA / QLoRA** 实战；Python 脚本侧重可复现的 QLoRA 训练与对比推理。

## 特性

- 使用 `transformers + peft + bitsandbytes` 进行 4-bit LoRA 训练
- `modelscope` 一键下载模型权重
- 以 `essays.csv` 构建结构化写作指令数据集
- 训练完成后提供基座/微调对比生成

## 目录结构

```
.
├── train.py                 # QLoRA 训练脚本（GLM-4-9B-0414）
├── generate.py              # 基座 vs LoRA 对比生成
├── essays.csv               # 训练数据（议论文）
├── requirements.txt
├── 大模型全量微调.ipynb
├── 大模型LoRa微调.ipynb
├── 大模型QLoRa微调.ipynb
├── 微调对话测试.ipynb
└── 数据集/
		└── data/
				├── train.json
				├── eval.json
				└── dataset_info.json
```

## 环境要求

- Linux / Windows / macOS
- Python 3.10+
- 建议 NVIDIA GPU 显存 ≥ 24GB（32GB 更稳）

## 快速开始

### 1. 安装依赖

```
pip install -r requirements.txt
```

### 2. 准备数据

训练脚本默认读取项目根目录的 `essays.csv`。如需替换数据，请保持列名：

- `题目` / `评级` / `分数` / `文章` / `评语`

### 3. 开始训练（QLoRA）

```
python train.py
```

默认输出目录：`./lora_train_glm4_0414`

### 4. 推理对比

```
python generate.py
```

脚本会对同一提示词分别生成 **基座模型** 与 **LoRA 微调模型** 的输出，并打印对比结果。

## Notebook 使用说明

如果你更偏好交互式流程，可直接打开以下文件：

- `大模型全量微调.ipynb`
- `大模型LoRa微调.ipynb`
- `大模型QLoRa微调.ipynb`
- `微调对话测试.ipynb`

## 常见问题

- **显存不足怎么办？**
	- 下调 `max_seq_length`、`batch_size`，或提高 `gradient_accumulation_steps`。
- **模型下载失败？**
	- 训练脚本使用 `modelscope` 下载，请确保网络可访问并已配置好缓存目录。

## 免责声明

本项目仅用于学习与研究，请遵守对应模型与数据集的许可协议。



