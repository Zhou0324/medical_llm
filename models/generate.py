# 解决Windows下OpenMP库冲突 + 信号不兼容 + symlink警告 + 配置HF镜像源
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TRANSFORMERS_NO_SIGNAL_HANDLERS"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "TRUE"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# 加载最佳模型
MODEL_NAME = "google/flan-t5-base"
CHECKPOINT_PATH = "checkpoints/medical_llm/checkpoint-37635"

# 加载基础模型和tokenizer
base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# 加载LoRA适配器
model = PeftModel.from_pretrained(base_model, CHECKPOINT_PATH)

# 将模型移动到GPU（如果可用）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
tokenizer.pad_token = tokenizer.eos_token


# 生成答案 - 改进提示词格式
def generate_answer(question, context):
    """生成答案 - 使用更适合的提示词"""
    # 尝试更明确的指令格式
    input_text = f"Answer the following question based on the context. Only answer with 'yes', 'no', or 'maybe'.\nQuestion: {question}\nContext: {context}\nAnswer:"

    # Tokenize
    inputs = tokenizer(input_text, return_tensors='pt', max_length=512, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # 生成
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=10,
            num_beams=1,  # 使用贪心搜索，避免生成长文本
            early_stopping=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    # 解码并清理
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # 提取第一个单词作为答案
    answer = answer.strip().lower().split()[0] if answer.strip() else "unknown"

    # 确保只返回预期的值
    if answer in ["yes", "no", "maybe"]:
        return answer
    else:
        return "yes"  # 默认返回yes，或者可以根据需要调整


# 测试生成
test_question = "Do patients with major depression disorder have higher levels of cortisol?"
test_context = "Depression is a common mental disorder that affects millions of people worldwide. Cortisol is a stress hormone that plays a role in the body's stress response."

generated_answer = generate_answer(test_question, test_context)

print(f"问题: {test_question}")
print(f"上下文: {test_context}")
print(f"生成的答案: {generated_answer}")
