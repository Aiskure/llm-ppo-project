import torch
from transformers import pipeline


class SentimentRewardModelV2:
    """
    改进的情感奖励模型 - 使用三分类模型
    - 积极文本 -> 高奖励 (接近 +1)
    - 中性文本 -> 低奖励 (接近 0)
    - 消极文本 -> 负奖励 (接近 -1)
    """

    def __init__(self, device="cuda"):
        # 使用支持三分类的模型（包含 neutral）
        self.sentiment_pipe = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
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
            label = result["label"]
            score = result["score"]

            # 三分类映射
            if label == "positive":
                reward = score          # 0.5 到 1.0 → 积极
            elif label == "neutral":
                reward = 0.0            # 中性 → 0分
            else:  # negative
                reward = -score         # -1.0 到 -0.5 → 消极

            rewards.append(reward)

        return torch.tensor(rewards)


# 测试
if __name__ == "__main__":
    reward_model = SentimentRewardModelV2(device="cuda")

    test_texts = [
        "I love this movie! It was amazing!",
        "This is the worst movie I have ever seen.",
        "The weather is nice today.",
        "I hate everything about this.",
        "What a wonderful experience!",
        "I have a class this morning.",  # 中性句子
        "The movie was released in 2020.",  # 中性句子
    ]

    print("=" * 70)
    print("情感奖励测试 (V2 - 三分类)")
    print("=" * 70)

    rewards = reward_model.get_reward(test_texts)

    for text, reward in zip(test_texts, rewards):
        if reward > 0.3:
            emoji = "😊"
        elif reward > -0.3:
            emoji = "😐"
        else:
            emoji = "😢"
        print(f"{emoji} Reward: {reward.item():+.4f} | {text}")
