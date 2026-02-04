import torch
import torch.nn.functional as F


def compute_ppo_loss(old_log_probs, new_log_probs, advantages, epsilon=0.2):
    """
    计算 PPO-Clip Actor Loss

    这是 PPO 的核心！你在 CartPole 学过的 Clip 操作

    参数:
        old_log_probs: [seq_len]  旧策略的 log π(a|s)
        new_log_probs: [seq_len]  新策略的 log π(a|s)
        advantages:    [seq_len]  GAE 优势函数
        epsilon:       Clip 范围 (default 0.2)

    返回:
        actor_loss: 标量

    提示:
        1. 重要性权重: ratio = exp(new_log_probs - old_log_probs)
           为什么？因为 π_new / π_old = exp(log π_new - log π_old)

        2. 两个 surrogate:
           surr1 = ratio * advantages
           surr2 = clip(ratio, 1-ε, 1+ε) * advantages

        3. PPO 的核心思想：取最悲观的估计
           actor_loss = -min(surr1, surr2).mean()

           为什么是负号？因为我们要最大化目标函数（奖励），
           但优化器是 minimize loss
    """
    
    # 1. 计算 ratio
    ratio = torch.exp(new_log_probs - old_log_probs)

    # 2. 计算 surr1 和 surr2
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1-epsilon, 1+epsilon) * advantages 

    # 3. 计算 actor_loss
    actor_loss = -torch.min(surr1,surr2).mean()  

    return actor_loss


def compute_critic_loss(values, returns):
    """
    计算 Critic Loss (简单的 MSE)

    参数:
        values:  [seq_len]  Critic 预测的 V(s)
        returns: [seq_len]  GAE 计算的真实回报 R_t

    返回:
        critic_loss: 标量
    """
    # TODO: 手写 Critic Loss
    # 提示: F.mse_loss(...)
    critic_loss = F.mse_loss(values,returns)

    return critic_loss


# ========== 测试代码 ==========
if __name__ == "__main__":
    print("=" * 60)
    print("测试 PPO-Clip Loss 计算")
    print("=" * 60)

    # 模拟一个 episode 的数据
    seq_len = 5

    # 场景 1: Policy 几乎没变（训练初期）
    old_log_probs = torch.tensor([-1.0, -1.2, -0.9, -1.1, -1.0])
    new_log_probs = torch.tensor([-1.0, -1.2, -0.9, -1.1, -1.0])  # 几乎一样
    advantages = torch.tensor([0.5, 0.3, 0.2, 0.1, 0.8])
    values = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    returns = torch.tensor([0.6, 0.5, 0.5, 0.5, 1.3])

    actor_loss_1 = compute_ppo_loss(old_log_probs, new_log_probs, advantages)
    critic_loss_1 = compute_critic_loss(values, returns)

    print("\n场景 1: Policy 几乎没变")
    print(f"Old log probs: {old_log_probs.tolist()}")
    print(f"New log probs: {new_log_probs.tolist()}")
    print(f"Ratio 期望:     接近 1.0")
    print(f"Actor Loss:    {actor_loss_1.item():.4f}")
    print(f"Critic Loss:   {critic_loss_1.item():.4f}")

    # 场景 2: Policy 有小幅改进
    old_log_probs_2 = torch.tensor([-1.0, -1.2, -0.9, -1.1, -1.0])
    new_log_probs_2 = torch.tensor([-0.8, -1.0, -0.7, -0.9, -0.8])  # 提高了
    advantages_2 = torch.tensor([0.5, 0.3, 0.2, 0.1, 0.8])

    actor_loss_2 = compute_ppo_loss(old_log_probs_2, new_log_probs_2, advantages_2)

    print("\n场景 2: Policy 有小幅改进（log prob 变大 = 概率增加）")
    print(f"Old log probs: {old_log_probs_2.tolist()}")
    print(f"New log probs: {new_log_probs_2.tolist()}")
    print(f"Ratio 期望:     > 1.0 (因为新策略对好动作的概率更高)")
    print(f"Actor Loss:    {actor_loss_2.item():.4f}")

    # 场景 3: Policy 变化太大（会被 Clip）
    old_log_probs_3 = torch.tensor([-1.0, -1.2, -0.9, -1.1, -1.0])
    new_log_probs_3 = torch.tensor([0.5, 0.3, 0.6, 0.2, 0.4])  # 巨大变化
    advantages_3 = torch.tensor([0.5, 0.3, 0.2, 0.1, 0.8])

    actor_loss_3 = compute_ppo_loss(old_log_probs_3, new_log_probs_3, advantages_3, epsilon=0.2)

    print("\n场景 3: Policy 变化太大（应该被 Clip）")
    print(f"Old log probs: {old_log_probs_3.tolist()}")
    print(f"New log probs: {new_log_probs_3.tolist()}")
    print(f"Ratio 期望:     >> 1.0 (远大于 1.2，会被 clip)")
    print(f"Actor Loss:    {actor_loss_3.item():.4f}")

    # 检查逻辑
    print("\n" + "=" * 60)
    print("检查逻辑:")
    print("=" * 60)

    print("\n1. 场景1 (没变) vs 场景2 (改进): Actor Loss 应该不同")
    print(f"   场景1 Loss: {actor_loss_1.item():.4f}")
    print(f"   场景2 Loss: {actor_loss_2.item():.4f}")
    print(f"   场景2 应该更小 (因为策略更好): {actor_loss_2.item() < actor_loss_1.item()}")

    print("\n2. 场景3 的 ratio 应该被 clip 到 [0.8, 1.2] 范围")
    ratio_3 = torch.exp(new_log_probs_3 - old_log_probs_3)
    print(f"   实际 ratio: {ratio_3.tolist()}")
    print(f"   最大 ratio: {ratio_3.max().item():.2f} (应该远大于 1.2)")

    print("\n3. Critic Loss 应该是正数")
    print(f"   Critic Loss: {critic_loss_1.item():.4f} (> 0)")
