# # 解决Windows信号不兼容 + symlink警告 + 配置HF镜像源
# import os
#
# os.environ["TRANSFORMERS_NO_SIGNAL_HANDLERS"] = "TRUE"  # 禁用信号处理，解决SIGALRM错误
# os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "TRUE"
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
#
# from transformers import AutoTokenizer
# from datasets import load_dataset, DatasetDict
#
# # -------------------------- 核心配置（按需调整） --------------------------
# DATASET_NAME = "pubmed_qa"
# DATASET_CONFIG = "pqa_artificial"  # 10万样本，满足50000+要求
# TEST_SIZE = 0.05  # 验证集约5263条，满足5000+要求
# MODEL_NAME = "microsoft/BiomedVLP-CXR-BERT-specialized"
# MAX_LENGTH = 512
#
#
# # -------------------------------------------------------------------------
#
# def load_and_split_dataset():
#     """加载并拆分数据集"""
#     print(f"正在加载{DATASET_NAME}-{DATASET_CONFIG}数据集（约10万样本，首次下载需耐心等待）...")
#     raw_dataset = load_dataset(DATASET_NAME, DATASET_CONFIG)
#
#     # 拆分训练集和验证集
#     split_dataset = raw_dataset["train"].train_test_split(
#         test_size=TEST_SIZE,
#         seed=42,
#         shuffle=True
#     )
#
#     dataset = DatasetDict({
#         "train": split_dataset["train"],
#         "validation": split_dataset["test"]
#     })
#
#     print(f"原始拆分后 - 训练集大小: {len(dataset['train']):,} | 验证集大小: {len(dataset['validation']):,}")
#     return dataset
#
#
# def preprocess_data(example, tokenizer, max_length):
#     """修正后的预处理函数"""
#     # 处理嵌套的context
#     context_list = example["context"]["contexts"]
#     context_str = " ".join(context_list) if context_list else "No context provided."
#
#     # 构造输入文本
#     input_text = f"Question: {example['question']}\nContext: {context_str}"
#
#     # Tokenize输入（移除return_tensors='pt'）
#     input_encodings = tokenizer(
#         input_text,
#         max_length=max_length,
#         truncation=True,
#         padding="max_length",
#         return_attention_mask=True,
#         return_token_type_ids=False
#     )
#
#     # 处理标签（答案）
#     target_text = example["final_decision"]
#     label_encodings = tokenizer(
#         target_text,
#         max_length=8,
#         truncation=True,
#         padding="max_length",
#         return_attention_mask=False
#     )
#
#     return {
#         "input_ids": input_encodings["input_ids"],
#         "attention_mask": input_encodings["attention_mask"],
#         "labels": label_encodings["input_ids"]
#     }
#
#
# if __name__ == "__main__":
#     # 1. 加载并拆分数据集
#     dataset = load_and_split_dataset()
#
#     # 2. 加载Tokenizer（添加trust_remote_code=True）
#     print(f"\n正在加载{MODEL_NAME}的Tokenizer...")
#     tokenizer = AutoTokenizer.from_pretrained(
#         MODEL_NAME,
#         trust_remote_code=True  # 允许执行自定义代码，解决加载错误
#     )
#
#     # 3. 预处理数据集
#     print("\n开始预处理数据...")
#     preprocessed_dataset = dataset.map(
#         preprocess_data,
#         fn_kwargs={"tokenizer": tokenizer, "max_length": MAX_LENGTH},
#         batched=False,
#         remove_columns=dataset["train"].column_names
#     )
#
#     # 4. 验证结果
#     train_size = len(preprocessed_dataset["train"])
#     val_size = len(preprocessed_dataset["validation"])
#
#     print(f"\n✅ 数据预处理完成！")
#     print(f"预处理后的训练集大小: {train_size:,}（≥50000，符合预期）")
#     print(f"预处理后的验证集大小: {val_size:,}（≥5000，符合预期）")
#     print(f"✅ 预处理后数据集大小与原始拆分后一致（验证通过）")


# data/preprocess_data.py
import os
from transformers import AutoTokenizer
from datasets import load_dataset, DatasetDict

# 环境配置（解决Windows兼容性 & 加速下载）
os.environ["TRANSFORMERS_NO_SIGNAL_HANDLERS"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "TRUE"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 核心配置
DATASET_NAME = "pubmed_qa"
DATASET_CONFIG = "pqa_artificial"
TEST_SIZE = 0.05
# MODEL_NAME = "microsoft/BiomedVLP-CXR-BERT-specialized"
# 在 preprocess_data.py 第122行修改：
MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"  # 或 "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
MAX_LENGTH = 512


def load_and_split_dataset():
    """加载数据集并拆分为 train/validation"""
    print(f"⏳ 正在加载 {DATASET_NAME}-{DATASET_CONFIG} 数据集...")
    raw_dataset = load_dataset(DATASET_NAME, DATASET_CONFIG)
    split_dataset = raw_dataset["train"].train_test_split(
        test_size=TEST_SIZE,
        seed=42,
        shuffle=True
    )
    dataset = DatasetDict({
        "train": split_dataset["train"],
        "validation": split_dataset["test"]
    })
    print(f"✅ 拆分完成：train={len(dataset['train']):,}, val={len(dataset['validation']):,}")
    return dataset


def preprocess_data(example, tokenizer, max_length):
    """预处理单个样本"""
    # 处理嵌套 context
    context_list = example["context"]["contexts"]
    context_str = " ".join(context_list) if context_list else "No context provided."

    # 构造输入文本
    input_text = f"Question: {example['question']}\nContext: {context_str}"

    # Tokenize 输入
    input_encodings = tokenizer(
        input_text,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_attention_mask=True,
        return_token_type_ids=False
    )

    # Tokenize 标签（答案）
    target_text = example["final_decision"]
    label_encodings = tokenizer(
        target_text,
        max_length=8,
        truncation=True,
        padding="max_length",
        return_attention_mask=False
    )

    return {
        "input_ids": input_encodings["input_ids"],
        "attention_mask": input_encodings["attention_mask"],
        "labels": label_encodings["input_ids"]
    }


def get_preprocessed_dataset():
    """主入口：返回预处理好的 DatasetDict"""
    dataset = load_and_split_dataset()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    preprocessed = dataset.map(
        preprocess_data,
        fn_kwargs={"tokenizer": tokenizer, "max_length": MAX_LENGTH},
        batched=False,
        remove_columns=dataset["train"].column_names
    )
    print(f"✅ 预处理完成：train={len(preprocessed['train']):,}, val={len(preprocessed['validation']):,}")
    return preprocessed
