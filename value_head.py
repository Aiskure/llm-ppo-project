import torch
import torch.nn as nn


class ValueHead(nn.Module):
    """
    值函数头 (Critic)

    不是独立模型，而是接在 GPT-2 后面的一个小网络
    输入: GPT-2 的 hidden states
    输出: 状态价值 V(s)

    为什么这样设计？
    - GPT-2 已经理解了文本
    - ValueHead 只需要把理解转化为一个分数
    - 比独立训练一个 Critic 快很多
    """

    def __init__(self, hidden_size=768):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, hidden_states):
        """
        参数:
            hidden_states: [batch, seq_len, hidden_size]  GPT-2 最后一层输出

        返回:
            values: [batch, seq_len]  每个位置的状态价值
        """
        return self.head(hidden_states).squeeze(-1)


# 测试
if __name__ == "__main__":
    value_head = ValueHead(hidden_size=768)

    # 模拟 GPT-2 的 hidden states
    batch_size = 4
    seq_len = 10
    hidden_size = 768

    dummy_hidden = torch.randn(batch_size, seq_len, hidden_size)
    values = value_head(dummy_hidden)

    print(f"输入形状: {dummy_hidden.shape}")   # [4, 10, 768]
    print(f"输出形状: {values.shape}")          # [4, 10]
    print(f"输出值示例: {values[0]}")
