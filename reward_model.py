import torch
from transformers import pipeline


class SentimentRewardModel:
    """
    情感奖励模型（对应 RLHF 流程中的 Reward Model）
    - 积极文本 -> 高奖励 (接近 +1)
    - 消极文本 -> 低奖励 (接近 -1)

    这个模型是冻结的，不参与训练
    """

    def __init__(self, device="cuda"):
        self.sentiment_pipe = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=0 if device == "cuda" else -1
        )

    def get_reward(self, texts):
        """
        计算文本的情感奖励

        参数:
            texts: 字符串或字符串列表

        返回:
            rewards: tensor [batch_size]
        """
        if isinstance(texts, str):
            texts = [texts]

        results = self.sentiment_pipe(texts)

        rewards = []
        for result in results:
            if result["label"] == "POSITIVE":
                reward = result["score"]   # 0 到 1
            else:
                reward = -result["score"]  # -1 到 0
            rewards.append(reward)

        return torch.tensor(rewards)


# 测试奖励模型
if __name__ == "__main__":
    reward_model = SentimentRewardModel(device="cuda")

    test_texts = [
        "I love this movie! It was amazing!",
        "This is the worst movie I have ever seen.",
        "The weather is nice today.",
        "I hate everything about this.",
        "What a wonderful experience!",
        "I have a class this morning."
    ]

    print("=" * 60)
    print("情感奖励测试")
    print("=" * 60)

    rewards = reward_model.get_reward(test_texts)

    for text, reward in zip(test_texts, rewards):
        emoji = "+" if reward > 0 else "-"
        print(f"[{emoji}] Reward: {reward.item():+.4f} | {text}")
