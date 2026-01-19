# %%
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import PeftModel
import torch

# 固定随机种子
seed = 42
set_seed(seed)
torch.manual_seed(seed)

# RTX 50 系列可开启 TF32 加速
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# 路径配置
base_model_dir = "./modelscope/GLM-4-9B-0414"
lora_dir = "./lora_train_glm4_0414"

# %%
print("正在加载分词器...")
tokenizer = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True)

# 定义生成函数 (优化了解析逻辑)
def generate_response(model, prompt_text):
    messages = [{"role": "user", "content": prompt_text}]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True
    ).to(model.device)

    # 再次固定种子，确保生成参数一致，差异仅来自模型本身
    set_seed(seed)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,      # 贪婪搜索，便于对比差异
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # 只解码新增的部分 (Input tokens 之后的 tokens)
    generated_ids = outputs[:, inputs['input_ids'].shape[1]:]
    response = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    return response.strip()

# %%
# 1. 加载基座模型 (RTX 5090 支持 BF16)
print("正在加载基座模型 (BF16)...")
model = AutoModelForCausalLM.from_pretrained(
    base_model_dir,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)
model.eval()

# 测试用例
test_prompt = """你是一个高中语文名师。请模仿高考优秀议论文的风格写作。要求逻辑严密，引用恰当，但请避免重复使用训练集中的陈旧素材，尝试结合新的社会热点。
要求严格遵循以下逻辑结构进行论证：
1. 概念剖析阐释：对核心概念的内涵、外延进行界定（是什么）。
2. 辩证关系构建：分析核心概念之间的对立统一、相辅相成等关系（关系是什么）。
3. 条件分析：探讨在何种条件下关系成立，或发生变化（为什么/怎么样）。
4. 转化分析：论述如何实现概念间的良性转化，或避免恶性转化（怎么办）。
5. 现实意义分析：结合当下社会现实、时代背景谈其价值（归宿哪里）。
题目如下：
> 运动员在中长跑时会出现“极点”反应：呼吸艰难，四肢乏力。但通过调整节奏、激发斗志，越过极点后，身体会重获活力，奔跑会进入新阶段。这样的现象被称为“第二次呼吸”。其实，很多领域都存在类似现象。
> 请以“由‘第二次呼吸’说开去”为题，写一篇议论文。
> 要求：论点明确，论据充实，论证合理；语言流畅，书写清晰。"""

print("-" * 30)
print("正在生成【基座模型】回复...")
base_response = generate_response(model, test_prompt)
print("基座生成完成。")

# %%
# 2. 动态挂载 LoRA 权重 (无需重新加载模型，直接在内存中叠加)
print("-" * 30)
print("正在挂载 LoRA 适配器...")
model = PeftModel.from_pretrained(model, lora_dir)
model.eval() # 切换回推理模式

print("正在生成【LoRA微调后】回复...")
lora_response = generate_response(model, test_prompt)
print("微调生成完成。")

# %%
# 3. 打印对比
print("\n" + "="*20 + " 对比结果 " + "="*20)
print(f"【用户输入】:\n{test_prompt}\n")
print(f"【基座模型输出】:\n{base_response}\n")
print("-" * 60)
print(f"【LoRA微调输出】:\n{lora_response}\n")
print("="*50)