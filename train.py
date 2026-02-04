import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from ppo_model import PPOModel
from reference_model import ReferenceModel
from reward_model import SentimentRewardModel
from kl_divergence import compute_kl_divergence, compute_penalized_reward


# ========== 超参数 ==========
HYPERPARAMS = {
    # 模型
    "model_name": "gpt2",

    # 生成
    "max_new_tokens": 20,

    # PPO 核心参数
    "gamma": 0.99,          # 折扣因子
    "lam": 0.95,            # GAE lambda
    "epsilon": 0.2,         # Clip 范围
    "beta_init": 0.1,       # KL 惩罚系数初始值 ⭐ 降低初始值
    "c1": 0.5,              # Critic loss 权重
    "c2": 0.01,             # 熵正则权重

    # 自适应 KL 参数 ⭐ 新增
    "target_kl": 0.1,              # 目标 KL 值
    "kl_tolerance": 1.5,            # KL 容忍倍数 (超过 target*tolerance 增大 beta)
    "beta_min": 0.05,               # beta 下限
    "beta_max": 1.0,                # beta 上限
    "beta_adapt_rate": 1.2,         # beta 调整速率 ⭐ 更温和
    "ratio_clip_range": 2.0,        # Ratio 硬限制 [1/x, x]

    # 训练参数
    "num_iterations": 200,          # 外循环次数 ⭐ 增加到 200
    "samples_per_iteration": 16,    # 每轮生成多少个样本
    "ppo_epochs": 1,                # 每批数据更新次数
    "learning_rate": 2e-6,          # 学习率 ⭐ 稍微提高
    "weight_decay": 0.01,           # AdamW 权重衰减
    "max_grad_norm": 0.1,           # 梯度裁剪

    # Warmup 设置
    "warmup_iterations": 5,         # 前5个 iteration 用 warmup
    "warmup_lr_factor": 0.1,        # warmup 期间学习率 × 0.1

    # 设备
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# 提示词列表
PROMPTS = [
    "The movie was",
    "I think this product is",
    "My experience with this service was",
    "The food at this restaurant is",
    "This book is",
    "I feel that",
    "The weather today is",
    "My opinion on this is",
]


# ========== GAE 计算 (你手写的！) ==========
def compute_gae(rewards, values, gamma=0.99, lam=0.95):
    """
    计算 GAE (你在 train_gae_only.py 手写的版本)
    """
    T = len(rewards)
    advantages = torch.zeros(T)
    gae = 0.0

    for t in reversed(range(T)):
        next_value = values[t+1] if t < T - 1 else 0.0
        delta = rewards[t] + gamma * next_value - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae

    returns = advantages + torch.tensor(values)
    return advantages, returns


# ========== 计算 Policy 的 log probs ==========
def get_policy_log_probs(model, input_ids):
    """
    计算 Policy Model 对序列中每个 token 的 log 概率
    和 Reference Model 的 get_log_probs 逻辑一致

    参数:
        model:    PPOModel
        input_ids: [batch, seq_len]

    返回:
        log_probs: [batch, seq_len-1]
    """
    logits, _ = model(input_ids)  # logits: [batch, seq_len, vocab_size]
    log_probs_all = torch.log_softmax(logits, dim=-1)

    next_token_ids = input_ids[:, 1:].unsqueeze(-1)  # [batch, seq_len-1, 1]
    log_probs = log_probs_all[:, :-1, :].gather(2, next_token_ids).squeeze(-1)

    return log_probs


# ========== 训练主函数 ==========
def train():
    hp = HYPERPARAMS
    device = hp["device"]
    print(f"使用设备: {device}")
    print("=" * 60)

    # ===== 初始化四个模型 =====
    print("加载 Policy Model...")
    ppo_model = PPOModel(model_name=hp["model_name"], device=device)

    print("加载 Reference Model (冻结)...")
    ref_model = ReferenceModel(model_name=hp["model_name"], device=device)

    print("加载 Reward Model (冻结)...")
    reward_model = SentimentRewardModel(device=device)

    # ===== 优化器 (AdamW) =====
    # 只更新 Policy Model 和 Value Head
    optimizer = torch.optim.AdamW(
        ppo_model.parameters(),
        lr=hp["learning_rate"],
        weight_decay=hp["weight_decay"]
    )

    # ===== 自适应 KL 的 beta =====
    beta = hp["beta_init"]  # 可变的 beta

    # ===== 记录 =====
    history = {
        "reward":      [],   # 原始奖励
        "reward_pen":  [],   # KL 惩罚后的奖励
        "kl":          [],   # KL 散度
        "actor_loss":  [],
        "critic_loss": [],
        "entropy":     [],
        "ratio":       [],
        "beta":        [],   # ⭐ 记录 beta 变化
    }

    print("开始训练...")
    print("=" * 60)

    # ===== 外循环 =====
    for iteration in range(hp["num_iterations"]):

        # ============================================================
        # Warmup: 动态调整学习率（防止第一次更新爆炸）
        # ============================================================
        if iteration < hp["warmup_iterations"]:
            current_lr = hp["learning_rate"] * hp["warmup_lr_factor"]
            warmup_info = f" [Warmup: lr={current_lr:.2e}]"
        else:
            current_lr = hp["learning_rate"]
            warmup_info = ""

        # 更新优化器学习率
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr

        # ============================================================
        # Phase 1: Rollout — 用当前 Policy 生成数据
        # ============================================================
        all_samples = []

        for _ in range(hp["samples_per_iteration"]):
            prompt = np.random.choice(PROMPTS)

            # 生成文本 + 记录 log_probs 和 values
            result = ppo_model.generate_with_logprobs(
                prompt=prompt,
                max_new_tokens=hp["max_new_tokens"]
            )

            # Reward Model 打分
            raw_reward = reward_model.get_reward(result["full_text"])[0].item()

            # 计算 KL 散度 (Policy vs Reference)
            input_ids = ppo_model.tokenizer(
                result["full_text"], return_tensors="pt"
            )["input_ids"].to(device)

            with torch.no_grad():
                policy_log_probs = get_policy_log_probs(ppo_model, input_ids)
                ref_log_probs = ref_model.get_log_probs(input_ids)

            kl = compute_kl_divergence(policy_log_probs, ref_log_probs).item()

            # 修正奖励: r = r_t - β × KL (使用自适应 beta)
            penalized_reward = compute_penalized_reward(raw_reward, kl, beta)

            all_samples.append({
                **result,
                "raw_reward":      raw_reward,
                "kl":              kl,
                "penalized_reward": penalized_reward,
                "input_ids":       input_ids,
            })

        # ============================================================
        # Phase 2: 计算 GAE Advantage (你手写的！)
        # ============================================================
        # 每个 sample 单独计算 GAE
        for sample in all_samples:
            seq_len = len(sample["log_probs"])
            if seq_len == 0:
                sample["advantages"] = torch.tensor([])
                sample["returns"] = torch.tensor([])
                continue

            # 构造每步的奖励:
            # 中间步骤奖励为 0，最后一步才给最终奖励
            step_rewards = [0.0] * (seq_len - 1) + [sample["penalized_reward"]]

            advantages, returns = compute_gae(
                rewards=step_rewards,
                values=sample["values"],
                gamma=hp["gamma"],
                lam=hp["lam"]
            )
            sample["advantages"] = advantages
            sample["returns"] = returns

        # ============================================================
        # Phase 2.5: Batch 级别 Advantage 归一化 ⭐ 新增
        # ============================================================
        all_advs = []
        for sample in all_samples:
            if len(sample["advantages"]) > 0:
                all_advs.append(sample["advantages"])
        
        if len(all_advs) > 0:
            all_advs_cat = torch.cat(all_advs)
            adv_mean = all_advs_cat.mean()
            adv_std = all_advs_cat.std() + 1e-8
            
            for sample in all_samples:
                if len(sample["advantages"]) > 0:
                    sample["advantages"] = (sample["advantages"] - adv_mean) / adv_std

        # ============================================================
        # Phase 3: PPO 更新（内循环，多次更新同一批数据）
        # ============================================================
        iter_actor_loss  = 0.0
        iter_critic_loss = 0.0
        iter_entropy     = 0.0
        iter_ratio       = 0.0
        iter_kl          = 0.0  # ⭐ 追踪更新期间的 KL
        update_count     = 0
        early_stop       = False  # ⭐ KL early stopping 标志
        kl_exceed_count  = 0      # ⭐ 记录 KL 超标次数

        for epoch in range(hp["ppo_epochs"]):
            if early_stop:
                break
            # 打乱样本顺序
            indices = np.random.permutation(len(all_samples))

            for idx in indices:
                sample = all_samples[idx]
                input_ids = sample["input_ids"]  # [1, seq_len]
                seq_len = len(sample["log_probs"])

                if seq_len == 0:
                    continue

                # ----- 旧策略的 log probs（已经在 Rollout 时记录）-----
                old_log_probs = torch.tensor(sample["log_probs"]).to(device)  # [seq_len]

                # ----- 计算新策略的 log probs -----
                logits, values = ppo_model(input_ids)
                # logits: [1, full_seq_len, vocab_size]
                # values: [1, full_seq_len]

                log_probs_all = torch.log_softmax(logits, dim=-1)

                # 只取生成部分的 token 的 log prob
                # input_ids 的前 N 个 token 是 prompt，后面是生成的
                prompt_len = len(ppo_model.tokenizer(sample["prompt"])["input_ids"])
                # 生成部分的目标 token: input_ids[:, prompt_len:]
                generated_token_ids = input_ids[0, prompt_len:].unsqueeze(-1)  # [gen_len, 1]
                # 对应的 logits 位置: prompt_len-1 到 倒数第二个
                new_log_probs = log_probs_all[0, prompt_len - 1:-1, :].gather(
                    1, generated_token_ids
                ).squeeze(-1)  # [gen_len]

                # 截断到和 old_log_probs 一样长（可能因为 EOS 截断）
                min_len = min(len(new_log_probs), len(old_log_probs))
                new_log_probs = new_log_probs[:min_len]
                old_log_probs = old_log_probs[:min_len]

                # 生成部分对应的 values
                new_values = values[0, prompt_len - 1:-1][:min_len]  # [gen_len]

                # ----- 重要性权重 r_t = π_new / π_old (你手写的逻辑！) -----
                log_ratio = new_log_probs - old_log_probs
                ratio = torch.exp(log_ratio)  # [gen_len]
                
                # ⭐ Ratio 硬限制，防止极端值
                ratio = torch.clamp(
                    ratio, 
                    1.0 / hp["ratio_clip_range"], 
                    hp["ratio_clip_range"]
                )
                
                # ⭐ 计算近似 KL (用于 early stopping)
                # approx_kl ≈ (ratio - 1) - log(ratio) = (ratio - 1) - log_ratio
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()
                    iter_kl += approx_kl

                # ----- Advantage 和 Returns -----
                advantages = sample["advantages"][:min_len].to(device)
                returns    = sample["returns"][:min_len].to(device)
                
                # 注意：Advantage 已经在 Batch 级别归一化过了，这里不再单独归一化

                # ============================================================
                # PPO-Clip Actor Loss (你手写的逻辑！)
                # L_actor = -min(r_t * A, clip(r_t, 1-ε, 1+ε) * A)
                # ============================================================
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - hp["epsilon"], 1 + hp["epsilon"]) * advantages
                actor_loss = -torch.min(surr1, surr2).mean()

                # ============================================================
                # Critic Loss (MSE) (你手写的逻辑！)
                # L_critic = MSE(V_new, returns)
                # ============================================================
                critic_loss = F.mse_loss(new_values, returns)

                # ============================================================
                # Entropy (鼓励探索)
                # H = -Σ π log π
                # ============================================================
                probs = torch.softmax(logits[0, prompt_len - 1:-1, :], dim=-1)[:min_len]
                entropy = torch.distributions.Categorical(probs=probs).entropy().mean()

                # ============================================================
                # 总 Loss
                # L = L_actor + c1 * L_critic - c2 * H
                # ============================================================
                total_loss = actor_loss + hp["c1"] * critic_loss - hp["c2"] * entropy

                # ============================================================
                # Backpropagation
                # ============================================================
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    ppo_model.parameters(), hp["max_grad_norm"]
                )
                optimizer.step()

                # 记录
                iter_actor_loss  += actor_loss.item()
                iter_critic_loss += critic_loss.item()
                iter_entropy     += entropy.item()
                iter_ratio       += ratio.mean().item()
                update_count     += 1
                
                # ⭐ KL Early Stopping 检查
                if approx_kl > hp["target_kl"] * hp["kl_tolerance"]:
                    kl_exceed_count += 1
                    # 连续多次超标才 early stop
                    if kl_exceed_count >= 3:
                        early_stop = True
                        break

        # ============================================================
        # 记录和打印
        # ============================================================
        avg_raw_reward = np.mean([s["raw_reward"] for s in all_samples])
        avg_pen_reward = np.mean([s["penalized_reward"] for s in all_samples])
        avg_kl         = np.mean([s["kl"] for s in all_samples])

        history["reward"].append(avg_raw_reward)
        history["reward_pen"].append(avg_pen_reward)
        history["kl"].append(avg_kl)
        history["actor_loss"].append(iter_actor_loss / max(update_count, 1))
        history["critic_loss"].append(iter_critic_loss / max(update_count, 1))
        history["entropy"].append(iter_entropy / max(update_count, 1))
        history["ratio"].append(iter_ratio / max(update_count, 1))
        history["beta"].append(beta)  # ⭐ 记录当前 beta
        
        # ⭐ 记录 early stop 信息
        early_stop_info = " [KL-STOP]" if early_stop else ""
        
        # ============================================================
        # ⭐ 自适应 KL 惩罚: 根据 KL 调整 beta
        # ============================================================
        old_beta = beta
        if avg_kl > hp["target_kl"] * hp["kl_tolerance"]:
            # KL 太大，增大惩罚
            beta = min(beta * hp["beta_adapt_rate"], hp["beta_max"])
        elif avg_kl < hp["target_kl"] / hp["kl_tolerance"]:
            # KL 太小，可以放松惩罚（允许更多探索）
            beta = max(beta / hp["beta_adapt_rate"], hp["beta_min"])
        
        beta_change = "" if beta == old_beta else f" β: {old_beta:.3f}→{beta:.3f}"

        # 每 10 步打印一次（第1步也打印，用于监控 warmup）
        if (iteration + 1) % 10 == 0 or iteration == 0:
            print(f"\n[Iter {iteration+1:4d}]{warmup_info}{early_stop_info}{beta_change}")
            print(f"  Raw Reward:    {avg_raw_reward:+.4f}")
            print(f"  KL (rollout):  {avg_kl:.4f}  (target: {hp['target_kl']:.3f})")
            print(f"  Beta:          {beta:.3f}")
            print(f"  Pen Reward:    {avg_pen_reward:+.4f}")
            print(f"  Actor Loss:    {iter_actor_loss / max(update_count,1):.4f}")
            print(f"  Critic Loss:   {iter_critic_loss / max(update_count,1):.4f}")
            print(f"  Ratio:         {iter_ratio / max(update_count,1):.3f}")
            print(f"  Updates:       {update_count}")

            # 展示一个样本
            sample = all_samples[0]
            print(f"  Sample: '{sample['full_text'][:70]}...'")

    # 保存
    torch.save(ppo_model.state_dict(), "ppo_model_trained.pt")
    torch.save(history, "training_history.pt")
    print("\n训练完成!")
    print("模型已保存到 ppo_model_trained.pt")
    print("history 已保存到 training_history.pt")
    return history


if __name__ == "__main__":
    history = train()
