# 解决Windows下huggingface_hub的symlink警告
import os

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "TRUE"
# 配置Hugging Face镜像源，加速数据集下载
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from datasets import load_dataset


def load_pubmed_qa_dataset():
    """加载PubMed QA数据集并验证基本信息"""
    try:
        # 核心修正：config名称从'labeled'改为正确的'pqa_labeled'
        print("正在加载PubMed QA数据集（首次运行会下载，耐心等待）...")
        dataset = load_dataset("pubmed_qa", "pqa_labeled")

        # 1. 打印各数据集划分的大小（匹配你的预期）
        print("\n📊 数据集各划分大小:")
        # 检查是否有train/validation/test划分（pqa_labeled只有train，补充说明）
        if "train" in dataset:
            print(f"训练集大小: {len(dataset['train']):,}")
        if "validation" in dataset:
            print(f"验证集大小: {len(dataset['validation']):,}")
        else:
            print("验证集大小: 0 (pqa_labeled无独立验证集，可从训练集拆分)")
        if "test" in dataset:
            print(f"测试集大小: {len(dataset['test']):,}")
        else:
            print("测试集大小: 0 (pqa_labeled无独立测试集，可从训练集拆分)")

        # 2. 展示样本示例（匹配你的预期格式）
        print("\n📝 样本示例:")
        sample = dataset['train'][0]  # 取第一个样本
        print(f"问题: {sample['question']}")
        # 拼接上下文（pubmed_qa的context是列表，需合并）
        context = " ".join(sample['context']['contexts'])
        print(f"上下文: {context[:200]}...")  # 截断上下文避免过长
        print(f"答案: {sample['final_decision']}")
        # 标签映射（yes→1, no→0, maybe→2）
        label_map = {"yes": 1, "no": 0, "maybe": 2}
        print(f"标签: {label_map.get(sample['final_decision'], '未知')}")

        # 3. 成功标志
        print("\n✅ 成功加载PubMed QA数据集！")
        return dataset

    except ValueError as e:
        print(f"\n❌ 配置错误：{e}")
        print("提示：PubMed QA的可用config为['pqa_artificial', 'pqa_labeled', 'pqa_unlabeled']")
    except Exception as e:
        print(f"\n❌ 加载失败：{str(e)}")
        print("排查方向：1. 网络是否能访问hf-mirror.com 2. datasets库是否更新到最新版")


if __name__ == "__main__":
    # 执行加载函数
    pubmed_dataset = load_pubmed_qa_dataset()