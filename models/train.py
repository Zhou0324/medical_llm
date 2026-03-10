# # 解决Windows下OpenMP库冲突 + 信号不兼容 + symlink警告 + 配置HF镜像源
# import os
#
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# os.environ["TRANSFORMERS_NO_SIGNAL_HANDLERS"] = "TRUE"
# os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "TRUE"
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
#
# import sys
# import os
# import torch
# import torch.nn as nn
# from transformers import (
#     AutoModelForSeq2SeqLM, AutoTokenizer, TrainingArguments, Trainer,
#     DataCollatorForSeq2Seq, Seq2SeqTrainingArguments, Seq2SeqTrainer
# )
# from peft import LoraConfig, get_peft_model
# from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
# import numpy as np
#
# # 添加项目根目录到Python路径
# project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# sys.path.insert(0, project_root)
#
# # -------------------------- 核心配置（统一配置） --------------------------
# MODEL_NAME = "google/flan-t5-base"  # 改用更适合生成任务的T5模型
# LORA_R = 64
# LORA_ALPHA = 128
# LORA_DROPOUT = 0.05
# TARGET_MODULES = ["q", "v"]  # T5模型的注意力层名称
# MAX_LENGTH = 512
#
#
# def load_and_preprocess_data():
#     """加载并预处理数据集"""
#     try:
#         from data.preprocess_data import get_preprocessed_dataset
#         print("🔍 正在加载并预处理数据集...")
#         preprocessed_dataset = get_preprocessed_dataset()
#         train_dataset = preprocessed_dataset["train"]
#         val_dataset = preprocessed_dataset["validation"]
#         print(f"✅ 数据集加载成功：train={len(train_dataset)}, val={len(val_dataset)}")
#         return train_dataset, val_dataset
#     except Exception as e:
#         print(f"❌ 数据集加载失败：{e}")
#         sys.exit(1)
#
#
# def preprocess_for_generation(example):
#     """为生成任务预处理数据（兼容多种数据集结构）"""
#     try:
#         # 处理context字段 - 兼容不同数据集结构
#         context_str = "No context provided."
#
#         # 尝试多种可能的context结构
#         if "context" in example:
#             context_data = example["context"]
#             if isinstance(context_data, dict) and "contexts" in context_data:
#                 # 标准结构：{"contexts": [...]}
#                 context_list = context_data["contexts"]
#                 if isinstance(context_list, list) and len(context_list) > 0:
#                     context_str = " ".join(context_list)
#             elif isinstance(context_data, list):
#                 # 直接是列表结构
#                 if len(context_data) > 0:
#                     context_str = " ".join(context_data)
#             else:
#                 # 其他情况，转字符串
#                 context_str = str(context_data)
#         elif "contexts" in example:
#             # 直接有contexts键
#             contexts_data = example["contexts"]
#             if isinstance(contexts_data, list) and len(contexts_data) > 0:
#                 context_str = " ".join(contexts_data)
#             else:
#                 context_str = str(contexts_data)
#
#         # 构造输入文本
#         question = example.get("question", "")
#         input_text = f"Question: {question} Context: {context_str}"
#
#         # 标签就是答案
#         target_text = example.get("final_decision", example.get("answer", "unknown"))
#
#         return {
#             "input_text": input_text,
#             "target_text": target_text,
#             "final_decision": example.get("final_decision", "unknown")
#         }
#     except Exception as e:
#         print(f"预处理错误: {e}, 示例: {example}")
#         # 返回默认值，让训练继续
#         return {
#             "input_text": "Question: unknown Context: No context provided.",
#             "target_text": "unknown",
#             "final_decision": "unknown"
#         }
#
# def tokenize_function(example, tokenizer):
#     """Tokenize函数（增加异常处理）"""
#     try:
#         # 编码输入
#         model_inputs = tokenizer(
#             example["input_text"],
#             max_length=MAX_LENGTH,
#             truncation=True,
#             padding=False
#         )
#
#         # 编码标签
#         labels = tokenizer(
#             example["target_text"],
#             max_length=32,
#             truncation=True,
#             padding=False
#         )
#
#         model_inputs["labels"] = labels["input_ids"]
#         return model_inputs
#     except Exception as e:
#         print(f"Tokenization error: {e}")
#         # 返回空数据，让训练继续
#         return {
#             "input_ids": [tokenizer.pad_token_id],
#             "attention_mask": [0],
#             "labels": [tokenizer.pad_token_id]
#         }
#
#
# def compute_bleu_metrics(eval_pred, tokenizer):
#     """计算BLEU指标"""
#     predictions, labels = eval_pred
#
#     # 解码预测结果
#     decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
#
#     # 解码标签（处理padding）
#     labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
#     decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
#
#     # 计算BLEU分数
#     bleu_scores = []
#     smoothing = SmoothingFunction().method1
#
#     for pred, label in zip(decoded_preds, decoded_labels):
#         # 将文本转换为token列表
#         pred_tokens = pred.split()
#         label_tokens = [label.split()]  # references需要是列表的列表
#
#         if len(pred_tokens) > 0 and len(label_tokens[0]) > 0:
#             bleu = sentence_bleu(label_tokens, pred_tokens, smoothing_function=smoothing)
#             bleu_scores.append(bleu)
#         else:
#             bleu_scores.append(0.0)
#
#     # 计算准确率（完全匹配）
#     exact_matches = [1 if pred.strip() == label.strip() else 0
#                      for pred, label in zip(decoded_preds, decoded_labels)]
#
#     return {
#         "bleu": np.mean(bleu_scores),
#         "accuracy": np.mean(exact_matches)
#     }
#
#
# def setup_lora_model():
#     """配置LoRA模型"""
#     print(f"正在加载模型: {MODEL_NAME}...")
#
#     # 加载预训练模型和tokenizer
#     model = AutoModelForSeq2SeqLM.from_pretrained(
#         MODEL_NAME,
#         trust_remote_code=True
#     )
#
#     tokenizer = AutoTokenizer.from_pretrained(
#         MODEL_NAME,
#         trust_remote_code=True
#     )
#
#     # 配置LoRA
#     lora_config = LoraConfig(
#         r=LORA_R,
#         lora_alpha=LORA_ALPHA,
#         target_modules=TARGET_MODULES,
#         lora_dropout=LORA_DROPOUT,
#         bias="none",
#         task_type="SEQ_2_SEQ_LM"
#     )
#
#     model = get_peft_model(model, lora_config)
#     model.print_trainable_parameters()
#
#     return model, tokenizer
#
#
# def main():
#     """主训练函数"""
#     print("🚀 开始Medical LLM训练流程...")
#
#     # 1. 加载原始数据
#     train_dataset, val_dataset = load_and_preprocess_data()
#
#     # 2. 为生成任务预处理数据
#     print("🔄 预处理数据为生成格式...")
#     train_dataset = train_dataset.map(preprocess_for_generation)
#     val_dataset = val_dataset.map(preprocess_for_generation)
#
#     # 3. 设置模型和tokenizer
#     model, tokenizer = setup_lora_model()
#
#     # 4. Tokenize数据
#     print("🔄 Tokenizing数据...")
#     train_dataset = train_dataset.map(
#         lambda x: tokenize_function(x, tokenizer),
#         batched=False,
#         remove_columns=train_dataset.column_names
#     )
#     val_dataset = val_dataset.map(
#         lambda x: tokenize_function(x, tokenizer),
#         batched=False,
#         remove_columns=val_dataset.column_names
#     )
#
#     # 5. 配置训练参数（优化后的参数）
#     training_args = Seq2SeqTrainingArguments(
#         output_dir='checkpoints/medical_llm',
#         num_train_epochs=3,
#         per_device_train_batch_size=8,  # 增加batch size
#         per_device_eval_batch_size=8,
#         gradient_accumulation_steps=2,  # 模拟更大的batch size
#         warmup_steps=500,
#         weight_decay=0.01,
#         logging_dir='logs/medical_llm',
#         logging_steps=50,
#         evaluation_strategy="epoch",
#         save_strategy="epoch",
#         learning_rate=3e-4,  # 调整学习率
#         fp16=True,
#         report_to="none",
#         dataloader_pin_memory=False,
#         remove_unused_columns=False,
#         load_best_model_at_end=True,
#         metric_for_best_model="eval_bleu",
#         greater_is_better=True,
#         predict_with_generate=True,  # 生成式预测
#         generation_max_length=32,
#         generation_num_beams=4,
#     )
#
#     # 6. 创建训练器
#     trainer = Seq2SeqTrainer(
#         model=model,
#         args=training_args,
#         train_dataset=train_dataset,
#         eval_dataset=val_dataset,
#         tokenizer=tokenizer,
#         data_collator=DataCollatorForSeq2Seq(
#             tokenizer=tokenizer,
#             model=model,
#             padding=True
#         ),
#         compute_metrics=lambda x: compute_bleu_metrics(x, tokenizer),
#     )
#
#     # 7. 开始训练
#     print("\n🚀 开始训练...")
#     trainer.train()
#
#     # 8. 最终评估
#     print("\n📊 最终评估结果:")
#     final_metrics = trainer.evaluate()
#     print(f"验证损失: {final_metrics['eval_loss']:.4f}")
#     print(f"验证BLEU: {final_metrics['eval_bleu']:.4f}")
#     print(f"验证准确率: {final_metrics['eval_accuracy']:.4f}")
#
#     # 9. 保存模型
#     print("\n💾 保存模型...")
#     trainer.save_model('checkpoints/medical_llm/final')
#     tokenizer.save_pretrained('checkpoints/medical_llm/final')
#
#     print("🎉 训练完成！")
#
#
# if __name__ == "__main__":
#     main()



# 解决Windows下OpenMP库冲突 + 信号不兼容 + symlink警告 + 配置HF镜像源
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TRANSFORMERS_NO_SIGNAL_HANDLERS"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "TRUE"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import sys
import os
import torch
import torch.nn as nn
from transformers import (
    AutoModelForSeq2SeqLM, AutoTokenizer, TrainingArguments, Trainer,
    DataCollatorForSeq2Seq, Seq2SeqTrainingArguments, Seq2SeqTrainer
)
from peft import LoraConfig, get_peft_model
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import numpy as np

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# -------------------------- 核心配置（统一配置） --------------------------
MODEL_NAME = "google/flan-t5-base"  # 改用更适合生成任务的T5模型
LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q", "v"]  # T5模型的注意力层名称
MAX_LENGTH = 512

def load_and_preprocess_data():
    """加载并预处理数据集"""
    try:
        from data.preprocess_data import get_preprocessed_dataset
        print("🔍 正在加载并预处理数据集...")
        preprocessed_dataset = get_preprocessed_dataset()
        train_dataset = preprocessed_dataset["train"]
        val_dataset = preprocessed_dataset["validation"]
        print(f"✅ 数据集加载成功：train={len(train_dataset)}, val={len(val_dataset)}")
        return train_dataset, val_dataset
    except Exception as e:
        print(f"❌ 数据集加载失败：{e}")
        sys.exit(1)


def preprocess_for_generation(example):
    """为生成任务预处理数据（兼容多种数据集结构）"""
    try:
        # 处理context字段 - 兼容不同数据集结构
        context_str = "No context provided."

        # 尝试多种可能的context结构
        if "context" in example:
            context_data = example["context"]
            if isinstance(context_data, dict) and "contexts" in context_data:
                # 标准结构：{"contexts": [...]}
                context_list = context_data["contexts"]
                if isinstance(context_list, list) and len(context_list) > 0:
                    context_str = " ".join(context_list)
            elif isinstance(context_data, list):
                # 直接是列表结构
                if len(context_data) > 0:
                    context_str = " ".join(context_data)
            else:
                # 其他情况，转字符串
                context_str = str(context_data)
        elif "contexts" in example:
            # 直接有contexts键
            contexts_data = example["contexts"]
            if isinstance(contexts_data, list) and len(contexts_data) > 0:
                context_str = " ".join(contexts_data)
            else:
                context_str = str(contexts_data)

        # 构造输入文本
        question = example.get("question", "")
        input_text = f"Question: {question} Context: {context_str}"

        # 标签就是答案
        target_text = example.get("final_decision", example.get("answer", "unknown"))

        return {
            "input_text": input_text,
            "target_text": target_text,
            "final_decision": example.get("final_decision", "unknown")
        }
    except Exception as e:
        print(f"预处理错误: {e}, 示例: {example}")
        # 返回默认值，让训练继续
        return {
            "input_text": "Question: unknown Context: No context provided.",
            "target_text": "unknown",
            "final_decision": "unknown"
        }


def tokenize_function(example, tokenizer):
    """Tokenize函数（增加异常处理）"""
    try:
        # 编码输入
        model_inputs = tokenizer(
            example["input_text"],
            max_length=MAX_LENGTH,
            truncation=True,
            padding=False
        )

        # 编码标签
        labels = tokenizer(
            example["target_text"],
            max_length=32,
            truncation=True,
            padding=False
        )

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    except Exception as e:
        print(f"Tokenization error: {e}")
        # 返回空数据，让训练继续
        return {
            "input_ids": [tokenizer.pad_token_id],
            "attention_mask": [0],
            "labels": [tokenizer.pad_token_id]
        }


def compute_bleu_metrics(eval_pred, tokenizer):
    """计算BLEU指标"""
    predictions, labels = eval_pred

    # 解码预测结果
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)

    # 解码标签（处理padding）
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # 计算BLEU分数
    bleu_scores = []
    smoothing = SmoothingFunction().method1

    for pred, label in zip(decoded_preds, decoded_labels):
        # 将文本转换为token列表
        pred_tokens = pred.split()
        label_tokens = [label.split()]  # references需要是列表的列表

        if len(pred_tokens) > 0 and len(label_tokens[0]) > 0:
            bleu = sentence_bleu(label_tokens, pred_tokens, smoothing_function=smoothing)
            bleu_scores.append(bleu)
        else:
            bleu_scores.append(0.0)

    # 计算准确率（完全匹配）
    exact_matches = [1 if pred.strip() == label.strip() else 0
                     for pred, label in zip(decoded_preds, decoded_labels)]

    return {
        "bleu": np.mean(bleu_scores),
        "accuracy": np.mean(exact_matches)
    }


def setup_lora_model():
    """配置LoRA模型"""
    print(f"正在加载模型: {MODEL_NAME}...")

    # 加载预训练模型和tokenizer
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    # 配置LoRA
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

    return model, tokenizer


# def main():
#     """主训练函数"""
#     print("🚀 开始Medical LLM训练流程...")
#
#     # 1. 加载原始数据
#     train_dataset, val_dataset = load_and_preprocess_data()
#
#     # 2. 为生成任务预处理数据
#     print("🔄 预处理数据为生成格式...")
#     train_dataset = train_dataset.map(preprocess_for_generation)
#     val_dataset = val_dataset.map(preprocess_for_generation)
#
#     # 3. 设置模型和tokenizer
#     model, tokenizer = setup_lora_model()
#
#     # 4. Tokenize数据
#     print("🔄 Tokenizing数据...")
#     train_dataset = train_dataset.map(
#         lambda x: tokenize_function(x, tokenizer),
#         batched=False,
#         remove_columns=train_dataset.column_names
#     )
#     val_dataset = val_dataset.map(
#         lambda x: tokenize_function(x, tokenizer),
#         batched=False,
#         remove_columns=val_dataset.column_names
#     )
#
#     # 5. 配置训练参数（已修复：使用 eval_strategy 而非 evaluation_strategy）
#     training_args = Seq2SeqTrainingArguments(
#         output_dir='checkpoints/medical_llm',
#         num_train_epochs=3,
#         per_device_train_batch_size=8,  # 增加batch size
#         per_device_eval_batch_size=8,
#         gradient_accumulation_steps=2,  # 模拟更大的batch size
#         warmup_steps=500,
#         weight_decay=0.01,
#         logging_dir='logs/medical_llm',
#         logging_steps=50,
#         eval_strategy="epoch",  # ✅ 正确参数名：eval_strategy（非 evaluation_strategy）
#         save_strategy="epoch",
#         learning_rate=3e-4,  # 调整学习率
#         fp16=True,
#         report_to="none",
#         dataloader_pin_memory=False,
#         remove_unused_columns=False,
#         load_best_model_at_end=True,
#         metric_for_best_model="eval_bleu",
#         greater_is_better=True,
#         predict_with_generate=True,  # 生成式预测
#         generation_max_length=32,
#         generation_num_beams=4,
#     )
#
#     # 6. 创建训练器
#     trainer = Seq2SeqTrainer(
#         model=model,
#         args=training_args,
#         train_dataset=train_dataset,
#         eval_dataset=val_dataset,
#         tokenizer=tokenizer,
#         data_collator=DataCollatorForSeq2Seq(
#             tokenizer=tokenizer,
#             model=model,
#             padding=True
#         ),
#         compute_metrics=lambda x: compute_bleu_metrics(x, tokenizer),
#     )
#
#     # 7. 开始训练
#     print("\n🚀 开始训练...")
#     trainer.train()
#
#     # 8. 最终评估
#     print("\n📊 最终评估结果:")
#     final_metrics = trainer.evaluate()
#     print(f"验证损失: {final_metrics['eval_loss']:.4f}")
#     print(f"验证BLEU: {final_metrics['eval_bleu']:.4f}")
#     print(f"验证准确率: {final_metrics['eval_accuracy']:.4f}")
#
#     # 9. 保存模型
#     print("\n💾 保存模型...")
#     trainer.save_model('checkpoints/medical_llm/final')
#     tokenizer.save_pretrained('checkpoints/medical_llm/final')
#
#     print("🎉 训练完成！")
#
#
# if __name__ == "__main__":
#     main()
def main():
    """主训练函数"""
    print("🚀 开始Medical LLM训练流程...")

    # 1. 加载原始数据
    train_dataset, val_dataset = load_and_preprocess_data()

    # 2. 为生成任务预处理数据
    print("🔄 预处理数据为生成格式...")
    train_dataset = train_dataset.map(preprocess_for_generation)
    val_dataset = val_dataset.map(preprocess_for_generation)

    # 3. 设置模型和tokenizer
    model, tokenizer = setup_lora_model()

    # 4. Tokenize数据
    print("🔄 Tokenizing数据...")
    train_dataset = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=False,
        remove_columns=train_dataset.column_names
    )
    val_dataset = val_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=False,
        remove_columns=val_dataset.column_names
    )

    # 5. 配置训练参数（已修复：使用 eval_strategy 而非 evaluation_strategy）
    training_args = Seq2SeqTrainingArguments(
        output_dir='checkpoints/medical_llm',
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir='logs/medical_llm',
        logging_steps=50,
        eval_strategy="epoch",  # ✅ 正确
        save_strategy="epoch",
        learning_rate=3e-4,
        fp16=True,
        report_to="none",
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        load_best_model_at_end=True,
        metric_for_best_model="eval_bleu",
        greater_is_better=True,
        predict_with_generate=True,
        generation_max_length=32,
        generation_num_beams=4,
    )

    # 6. 创建训练器 —— ⚠️ 关键修复：移除 tokenizer=tokenizer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        # tokenizer=tokenizer,  # ❌ 删除这一行！Seq2SeqTrainer 不接受此参数
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            padding=True
        ),
        compute_metrics=lambda x: compute_bleu_metrics(x, tokenizer),
    )

    # 7. 开始训练
    print("\n🚀 开始训练...")
    trainer.train()

    # 8. 最终评估
    print("\n📊 最终评估结果:")
    final_metrics = trainer.evaluate()
    print(f"验证损失: {final_metrics['eval_loss']:.4f}")
    print(f"验证BLEU: {final_metrics['eval_bleu']:.4f}")
    print(f"验证准确率: {final_metrics['eval_accuracy']:.4f}")

    # 9. 保存模型
    print("\n💾 保存模型...")
    trainer.save_model('checkpoints/medical_llm/final')
    tokenizer.save_pretrained('checkpoints/medical_llm/final')

    print("🎉 训练完成！")


if __name__ == "__main__":
    main()
