import torch


def compute_gae(rewards, values, gamma=0.99, lam=0.95):
    """
    计算 GAE (Generalized Advantage Estimation)

    你在 CartPole 学过的 GAE 递推！

    参数:
        rewards: [seq_len]  每步奖励 (最后一步才有真实奖励)
        values:  [seq_len]  每步的 V(s)
        gamma:   折扣因子
        lam:     GAE lambda

    返回:
        advantages: [seq_len]  优势函数 A_t
        returns:    [seq_len]  回报 R_t = A_t + V(s_t)

    提示:
        1. 从后往前遍历: for t in reversed(range(T))
        2. TD error: δ_t = r_t + γV(s_{t+1}) - V(s_t)
        3. GAE 递推:  A_t = δ_t + γλA_{t+1}
        4. 最后一步: next_value = 0
    """
    T = len(rewards)
    advantages = torch.zeros(T)
    gae = 0.0

    for t in reversed(range(T)):

        next_value = values[t+1] if t < T - 1 else 0.0
        delta = rewards[t] + gamma * next_value - values[t]

        gae = delta + gamma*lam*gae

        advantages[t] = gae

    returns = advantages + torch.tensor(values) #记得要变为tensor

    return advantages, returns


# ========== 测试代码 ==========
if __name__ == "__main__":
    print("=" * 60)
    print("测试 GAE 计算")
    print("=" * 60)

    # 模拟一个 LLM 生成的 episode
    seq_len = 5

    # 场景 1: 积极句子 (最后奖励 +0.8)
    rewards_pos = [0.0, 0.0, 0.0, 0.0, 0.8]  # 只有最后一步有奖励
    values_pos  = [0.1, 0.2, 0.3, 0.4, 0.5]  # Critic 的预测

    advantages_pos, returns_pos = compute_gae(rewards_pos, values_pos)

    print("\n场景 1: 积极句子 (r_final = +0.8)")
    print(f"Rewards:    {rewards_pos}")
    print(f"Values:     {values_pos}")
    print(f"Advantages: {advantages_pos.tolist()}")
    print(f"Returns:    {returns_pos.tolist()}")

    # 场景 2: 消极句子 (最后奖励 -0.5)
    rewards_neg = [0.0, 0.0, 0.0, 0.0, -0.5]
    values_neg  = [0.1, 0.2, 0.3, 0.4, 0.5]

    advantages_neg, returns_neg = compute_gae(rewards_neg, values_neg)

    print("\n场景 2: 消极句子 (r_final = -0.5)")
    print(f"Rewards:    {rewards_neg}")
    print(f"Values:     {values_neg}")
    print(f"Advantages: {advantages_neg.tolist()}")
    print(f"Returns:    {returns_neg.tolist()}")

    # 检查逻辑
    print("\n" + "=" * 60)
    print("检查逻辑:")
    print("=" * 60)
    print("\n1. Advantages 应该从后往前递减（GAE 的累积效应）")
    print(f"   场景1: {advantages_pos.tolist()}")
    print(f"   是否递减? {all(advantages_pos[i] >= advantages_pos[i+1] for i in range(len(advantages_pos)-1))}")

    print("\n2. 积极句子的 advantages 应该都是正的")
    print(f"   场景1 最后一步: {advantages_pos[-1].item():.4f} (应该 > 0)")

    print("\n3. 消极句子的 advantages 应该都是负的")
    print(f"   场景2 最后一步: {advantages_neg[-1].item():.4f} (应该 < 0)")

    print("\n4. Returns = Advantages + Values")
    print(f"   手动计算: {(advantages_pos + torch.tensor(values_pos)).tolist()}")
    print(f"   函数返回: {returns_pos.tolist()}")
    print(f"   是否相等? {torch.allclose(returns_pos, advantages_pos + torch.tensor(values_pos))}")
