import torch


def compute_kl_divergence(policy_log_probs, ref_log_probs):
    """
    计算 KL 散度: KL(π_policy || π_ref)

    公式: KL = E[ log(π_policy) - log(π_ref) ]
    也就是: KL = mean(policy_log_probs - ref_log_probs)

    参数:
        policy_log_probs: [batch, seq_len]  Policy Model 的 log 概率
        ref_log_probs:    [batch, seq_len]  Reference Model 的 log 概率

    返回:
        kl: 标量，平均 KL 散度
    """
    # KL(π || π_ref) = E_π[ log π - log π_ref ]
    kl = (policy_log_probs - ref_log_probs).mean()
    return kl


def compute_penalized_reward(reward, kl, beta=0.1):
    """
    计算带 KL 惩罚的奖励

    r_penalized = r_t - β × KL

    参数:
        reward: 原始奖励 (来自 Reward Model)
        kl:     KL 散度
        beta:   KL 惩罚系数

    返回:
        penalized_reward: 惩罚后的奖励
    """
    return reward - beta * kl


# 测试
if __name__ == "__main__":
    # 模拟数据
    batch_size = 4
    seq_len = 10

    # 开始时 policy 和 ref 差不多（刚复制的）
    ref_log_probs    = torch.randn(batch_size, seq_len)
    policy_log_probs = ref_log_probs + torch.randn(batch_size, seq_len) * 0.01  # 很小差异

    kl = compute_kl_divergence(policy_log_probs, ref_log_probs)
    print(f"训练初期 KL: {kl.item():.6f}  (应该很小)")

    # 训练一段时间后差异变大
    policy_log_probs_later = ref_log_probs + torch.randn(batch_size, seq_len) * 1.0  # 大差异

    kl_later = compute_kl_divergence(policy_log_probs_later, ref_log_probs)
    print(f"训练后期 KL:  {kl_later.item():.6f}  (应该更大)")

    # KL 惩罚
    reward = 0.8
    beta = 0.1
    print(f"\n原始奖励:      {reward}")
    print(f"惩罚后奖励(初期): {compute_penalized_reward(reward, kl.item(), beta):.4f}")
    print(f"惩罚后奖励(后期): {compute_penalized_reward(reward, kl_later.item(), beta):.4f}")
