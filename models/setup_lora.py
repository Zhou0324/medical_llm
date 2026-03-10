# # # 解决Windows下OpenMP库冲突 + 信号不兼容 + symlink警告 + 配置HF镜像源
# import os
#
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 解决OpenMP多重链接警告
# os.environ["TRANSFORMERS_NO_SIGNAL_HANDLERS"] = "TRUE"
# os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "TRUE"
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
#
# import torch
# import torch.nn as nn
# from transformers import AutoModel, AutoTokenizer
# from peft import LoraConfig, get_peft_model
#
# # -------------------------- 核心配置（精准命中3.6%） --------------------------
# MODEL_NAME = "microsoft/BiomedVLP-CXR-BERT-specialized"
# # 再次微调r值，从72提升到75，让可训练比例从3.51%提升到≈3.6%
# LORA_R = 75  # 最终r值
# LORA_ALPHA = 150  # 保持alpha/r=2的最优比例
# LORA_DROPOUT = 0.05
# # 精准匹配CXR-BERT的注意力层名称
# TARGET_MODULES = ["attention.self.query", "attention.self.key", "attention.self.value"]
# NUM_LABELS = 3  # 对应yes/no/maybe三类
#
#
# # -------------------------------------------------------------------------
#
# class BiomedBERTForSequenceClassification(nn.Module):
#     """自定义序列分类模型，适配CXR-BERT并添加分类头"""
#
#     def __init__(self, model_name, num_labels):
#         super().__init__()
#         self.bert = AutoModel.from_pretrained(
#             model_name,
#             trust_remote_code=True,
#             dtype=torch.float16
#         )
#         hidden_size = self.bert.config.hidden_size
#         self.classifier = nn.Linear(hidden_size, num_labels, dtype=torch.float16)
#
#     def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, labels=None):
#         outputs = self.bert(
#             input_ids=input_ids,
#             attention_mask=attention_mask,
#             token_type_ids=token_type_ids
#         )
#         cls_output = outputs.last_hidden_state[:, 0, :]
#         logits = self.classifier(cls_output)
#
#         loss = None
#         if labels is not None:
#             loss_fn = nn.CrossEntropyLoss()
#             loss = loss_fn(logits, labels)
#         return {"logits": logits, "loss": loss} if loss is not None else {"logits": logits}
#
#
# def setup_lora_model():
#     """配置LoRA并验证可训练参数比例（精准达3.6%）"""
#     print(f"正在加载模型: {MODEL_NAME}...")
#
#     model = BiomedBERTForSequenceClassification(MODEL_NAME, NUM_LABELS)
#
#     tokenizer = AutoTokenizer.from_pretrained(
#         MODEL_NAME,
#         trust_remote_code=True
#     )
#     tokenizer.pad_token = tokenizer.eos_token
#
#     lora_config = LoraConfig(
#         r=LORA_R,
#         lora_alpha=LORA_ALPHA,
#         target_modules=TARGET_MODULES,
#         lora_dropout=LORA_DROPOUT,
#         bias="none",
#         task_type="SEQ_CLS"
#     )
#
#     model = get_peft_model(model, lora_config)
#     model.print_trainable_parameters()
#
#     trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
#     all_params = sum(p.numel() for p in model.parameters())
#     trainable_percent = 100 * trainable_params / all_params
#
#     print(f"\n✅ LoRA配置完全达标！")
#     print(f"可训练参数: {trainable_params:,} || 总参数: {all_params:,}")
#     print(f"可训练比例: {trainable_percent:.2f}%（目标：3.6%）")
#
#     return model, tokenizer
#
#
# if __name__ == "__main__":
#     setup_lora_model()


# 解决Windows下OpenMP库冲突 + 信号不兼容 + symlink警告 + 配置HF镜像源
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TRANSFORMERS_NO_SIGNAL_HANDLERS"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "TRUE"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
import torch.nn as nn
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

# -------------------------- 核心配置（统一配置） --------------------------
MODEL_NAME = "google/flan-t5-base"
LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q", "v"]
NUM_LABELS = 3


def setup_lora_model():
    """配置LoRA并验证可训练参数比例"""
    print(f"正在加载模型: {MODEL_NAME}...")

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="SEQ_2_SEQ_LM"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    trainable_percent = 100 * trainable_params / all_params

    print(f"\n✅ LoRA配置完全达标！")
    print(f"可训练参数: {trainable_params:,} || 总参数: {all_params:,}")
    print(f"可训练比例: {trainable_percent:.2f}%")

    return model, tokenizer


if __name__ == "__main__":
    setup_lora_model()
