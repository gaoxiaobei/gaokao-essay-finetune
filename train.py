# %% [环境设置与导入]
import os
import torch
import warnings
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments, 
    Trainer, 
    default_data_collator,
    BitsAndBytesConfig
)
from datasets import load_dataset, DatasetDict
from modelscope.hub.snapshot_download import snapshot_download
from torch import nn

# 忽略不必要的警告
warnings.filterwarnings('ignore')
# 优化显存碎片整理
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# RTX 50 系列可开启 TF32 加速矩阵计算
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# %% [模型下载与路径配置]
os.environ["MODELSCOPE_ENDPOINT"] = "https://modelscope.cn"
model_id = "ZhipuAI/GLM-4-9B-0414" 
model_dir = snapshot_download(
    model_id,
    cache_dir="/root/.cache/modelscope",
    local_dir="./modelscope/GLM-4-9B-0414",
    max_workers=1,
    enable_file_lock=False,
    local_files_only=False
)

# %% [模型加载与量化配置 - RTX 5090]
# RTX 5090 支持 bfloat16，优先使用以提高吞吐与稳定性
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# 加载模型
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    quantization_config=bnb_config,
    device_map='auto',
    trust_remote_code=True
)

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
# GLM-4通常不需要手动设置padding_side为right，但设置了也没问题，保持你的原逻辑
tokenizer.padding_side = "right" 

# 为量化训练准备模型
model = prepare_model_for_kbit_training(model)

# 开启梯度检查点 (显存优化的核心)
model.gradient_checkpointing_enable()

# %% [LoRA 配置]
def resolve_lora_targets(model):
    """自动识别模型中的线性层用于LoRA微调"""
    linear_module_names = {
        name.split(".")[-1]
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
    }
    # GLM-4 常用模块名
    preferred = [
        "query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"
    ]
    targets = [name for name in preferred if name in linear_module_names]
    if not targets:
        targets = sorted(list(linear_module_names))
    return targets

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=resolve_lora_targets(model),
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM",
)

# 应用 LoRA
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# %% [数据加载]
# 确保当前目录下有 essays.csv
raw_dataset = load_dataset('csv', data_files='essays.csv')
split_dataset = raw_dataset['train'].train_test_split(test_size=0.1, seed=42)
dataset = DatasetDict({
    'train': split_dataset['train'],
    'validation': split_dataset['test']
})

# %% [数据处理逻辑]
def process_fun(example):
    questions = []
    answers = []
    
    # 定义你想要模型学习的核心结构指令
    # 这就像是给模型下达的“系统级指令”
    structure_instruction = (
        "要求严格遵循以下逻辑结构进行论证：\n"
        "1. 概念剖析阐释：对核心概念的内涵、外延进行界定（是什么）。\n"
        "2. 辩证关系构建：分析核心概念之间的对立统一、相辅相成等关系（关系是什么）。\n"
        "3. 条件分析：探讨在何种条件下关系成立，或发生变化（为什么/怎么样）。\n"
        "4. 转化分析：论述如何实现概念间的良性转化，或避免恶性转化（怎么办）。\n"
        "5. 现实意义分析：结合当下社会现实、时代背景谈其价值（归宿哪里）。\n"
    )

    high_grades = {"一类上", "一类中", "一类下", "二类上", "范文", "下水"}
    
    for title, grade, score, essay, comment in zip(
        example['题目'], example['评级'], example['分数'], example['文章'], example['评语']
    ):
        # 仅使用高质量样本进行结构微调
        # 低质量样本可能会“污染”模型的逻辑能力，建议此处只用高分样本
        if grade in high_grades:
            # 构建带有明确结构要求的 Prompt
            q = (
                "任务：深度议论文写作\n"
                f"题目：{title}\n"
                f"{structure_instruction}\n"
                "请根据以上结构要求，写一篇逻辑严密、论证充分的议论文。"
            )
            
            # 答案就是高质量的范文
            a = essay
            
            questions.append(q)
            answers.append(a)
            
    return {'question': questions, 'answer': answers}

# 执行数据清洗
process_data = dataset.map(
    process_fun,
    batched=True,
    remove_columns=dataset['train'].column_names
)

# %% [Tokenization]
def tokenizer_fun(examples):
    input_ids_list = []
    attention_masks = []
    labels_list = []

    for q, a in zip(examples['question'], examples['answer']):
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        full_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            tokenize=False,
            add_generation_prompt=False,
        )

        # 32G 显存可以尝试 max_length=2048，这里保守起见维持 1024，如有需要可自行增加
        max_seq_length = 1024 

        prompt_tokens = tokenizer(
            prompt_text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_seq_length,
        )
        full_tokens = tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_seq_length,
            padding="max_length",
        )

        input_ids = full_tokens["input_ids"]
        attention_mask = full_tokens["attention_mask"]
        labels = input_ids.copy()

        prompt_len = min(len(prompt_tokens["input_ids"]), len(labels))
        # Mask 掉 prompt 部分的 loss
        labels[:prompt_len] = [-100] * prompt_len
        # Mask 掉 padding 部分的 loss
        labels = [label if mask == 1 else -100 for label, mask in zip(labels, attention_mask)]

        input_ids_list.append(input_ids)
        attention_masks.append(attention_mask)
        labels_list.append(labels)

    return {
        "input_ids": input_ids_list,
        "attention_mask": attention_masks,
        "labels": labels_list,
    }

tokenized_dataset = process_data.map(
    tokenizer_fun,
    batched=True,
    remove_columns=process_data['train'].column_names
)

# %% [训练参数配置 - 32G显存优化版]
training_args = TrainingArguments(
    output_dir="./lora_train_glm4_0414",
    logging_steps=10,
    eval_strategy='epoch',
    num_train_epochs=3,
    
    # 【优化2】显存优化配置
    # 4-bit模型+LoRA占用约7G显存，32G显存非常宽裕
    # 增加Batch Size以提高训练速度
    per_device_train_batch_size=4,   # 修改：从 1 增加到 4 (显存够用)
    gradient_accumulation_steps=4,   # 修改：配合调整，总BS维持 16 (4*4)
    
    gradient_checkpointing=True,     # 保持开启
    optim="paged_adamw_8bit",        # 保持 8-bit 优化器
    
    learning_rate=2e-5,
    weight_decay=0.01,
    save_strategy='epoch',
    load_best_model_at_end=True,
    metric_for_best_model='eval_loss',
    
    # 【精度设置】RTX 5090 优先使用 bf16
    fp16=False,
    bf16=True,
    remove_unused_columns=False
)

# %% [开始训练]
trainer = Trainer(
    model=model,
    args=training_args,
    eval_dataset=tokenized_dataset["validation"],
    train_dataset=tokenized_dataset["train"],
    data_collator=default_data_collator,
)

print("开始训练...")
trainer.train()

# 保存模型
trainer.save_model('./lora_train_glm4_0414')
print("训练完成，模型已保存。")