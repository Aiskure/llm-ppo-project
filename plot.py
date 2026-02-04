import torch
import matplotlib.pyplot as plt

history = torch.load("training_history.pt", weights_only=False)

# 检查是否有 beta 记录（新版本功能）
has_beta = "beta" in history and len(history["beta"]) > 0

fig, axes = plt.subplots(2, 4 if has_beta else 3, figsize=(18 if has_beta else 15, 8))
fig.suptitle("LLM PPO Training — Sentiment Control (GPT-2) with Adaptive KL", fontsize=14)

iterations = range(len(history["reward"]))

# 1. Raw Reward
axes[0, 0].plot(iterations, history["reward"], color="green")
axes[0, 0].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
axes[0, 0].set_title("Raw Reward (Sentiment)")
axes[0, 0].set_ylabel("Reward")
axes[0, 0].grid(True)

# 2. Penalized Reward (KL 惩罚后)
axes[0, 1].plot(iterations, history["reward_pen"], color="darkgreen")
axes[0, 1].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
axes[0, 1].set_title("Penalized Reward (r - β*KL)")
axes[0, 1].set_ylabel("Reward")
axes[0, 1].grid(True)

# 3. KL Divergence
axes[0, 2].plot(iterations, history["kl"], color="red")
axes[0, 2].axhline(y=0.01, color="green", linestyle="--", alpha=0.7, label="Target KL")
axes[0, 2].set_title("KL Divergence (Policy vs Ref)")
axes[0, 2].set_ylabel("KL")
axes[0, 2].legend()
axes[0, 2].grid(True)

# 4. Actor Loss
axes[1, 0].plot(iterations, history["actor_loss"], color="blue")
axes[1, 0].set_title("Actor Loss (PPO-Clip)")
axes[1, 0].set_ylabel("Loss")
axes[1, 0].set_xlabel("Iteration")
axes[1, 0].grid(True)

# 5. Critic Loss
axes[1, 1].plot(iterations, history["critic_loss"], color="orange")
axes[1, 1].set_title("Critic Loss (MSE)")
axes[1, 1].set_ylabel("Loss")
axes[1, 1].set_xlabel("Iteration")
axes[1, 1].grid(True)

# 6. Importance Ratio
axes[1, 2].plot(iterations, history["ratio"], color="purple")
axes[1, 2].axhline(y=1.0, color="black", linestyle="--", alpha=0.5, label="1.0")
axes[1, 2].axhline(y=1.2, color="gray", linestyle=":", label="Clip range")
axes[1, 2].axhline(y=0.8, color="gray", linestyle=":")
axes[1, 2].set_title("Mean Importance Ratio")
axes[1, 2].set_ylabel("Ratio")
axes[1, 2].set_xlabel("Iteration")
axes[1, 2].legend()
axes[1, 2].grid(True)

# 7 & 8. Beta (if available)
if has_beta:
    # Top right: Beta over time
    axes[0, 3].plot(iterations, history["beta"], color="magenta", linewidth=2)
    axes[0, 3].set_title("Adaptive β (KL Penalty)")
    axes[0, 3].set_ylabel("β")
    axes[0, 3].set_yscale("log")  # Log scale for beta
    axes[0, 3].grid(True)
    
    # Bottom right: KL vs Target (zoomed)
    axes[1, 3].plot(iterations, history["kl"], color="red", label="Actual KL")
    axes[1, 3].axhline(y=0.01, color="green", linestyle="--", linewidth=2, label="Target")
    axes[1, 3].axhline(y=0.015, color="orange", linestyle=":", alpha=0.7, label="Upper bound")
    axes[1, 3].axhline(y=0.0067, color="blue", linestyle=":", alpha=0.7, label="Lower bound")
    axes[1, 3].set_title("KL vs Target (Adaptive Range)")
    axes[1, 3].set_ylabel("KL")
    axes[1, 3].set_xlabel("Iteration")
    axes[1, 3].legend(fontsize=8)
    axes[1, 3].grid(True)
    axes[1, 3].set_ylim(0, max(0.05, max(history["kl"]) * 1.1))

plt.tight_layout()
plt.savefig("llm_ppo_training.png", dpi=150, bbox_inches="tight")
plt.show()
print("图表已保存到 llm_ppo_training.png")
