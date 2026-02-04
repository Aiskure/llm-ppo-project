# LLM + PPO 情感可控生成 实践执行书 v2

## 项目概述

```
目标：使用 PPO 算法训练 GPT-2，使其生成更积极正面的文本
模型：GPT-2 small (124M 参数)
奖励：情感分析模型打分（积极 = 高分，消极 = 低分）
设备：RTX 5070 Ti 16GB（足够训练）
```

## v2 修复内容

```
1. ✅ 补完 train.py 的 PPO 更新逻辑（之前是 TODO）
2. ✅ 加入 Reference Model + KL 惩罚（防止生成质量崩溃）
3. ✅ Adam → AdamW（124M 参数模型应该用 AdamW）
```

---

## 核心概念对比

| 概念 | CartPole PPO | LLM PPO |
|------|-------------|---------|
| 状态 (State) | 4维向量 [位置,速度,角度,角速度] | Token 序列 [token_1, token_2, ...] |
| 动作 (Action) | 离散: 0(左) 或 1(右) | 离散: 从词汇表选择下一个 token |
| 动作空间大小 | 2 | 50257 (GPT-2 词汇表) |
| 策略网络 | 小型 MLP | GPT-2 (124M 参数) |
| 奖励 | 每步 +1（活着） | 情感分析模型打分 |
| Episode | 杆倒下结束 | 生成完整句子结束 |

## 四个模型全貌

```
✅ Policy Model (π_θ)     → GPT-2，要训练的模型
✅ Reference Model (π_ref) → GPT-2 的副本，冻结，用于计算 KL
✅ Reward Model            → DistilBERT 情感分析模型，冻结
✅ Value Model             → ValueHead，接在 GPT-2 后面
```

---

## 第1步：环境搭建

### 1.1 创建虚拟环境

```bash
mkdir -p ~/llm_ppo_project
cd ~/llm_ppo_project
uv venv .venv
source .venv/bin/activate
```

### 1.2 安装依赖

```bash
# PyTorch (CUDA 12.1)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Transformers
uv pip install transformers accelerate datasets

# 工具
uv pip install scipy numpy matplotlib tqdm
```

### 1.3 验证安装

创建 `test_setup.py`:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# 检查 GPU
print("=" * 50)
print("GPU 检查")
print("=" * 50)
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# 检查模型加载
print("\n" + "=" * 50)
print("模型加载测试")
print("=" * 50)
print("加载 GPT-2...")
model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")
print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

# 检查情感分析模型
print("\n加载情感分析模型...")
sentiment_pipe = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)
result = sentiment_pipe("I love this movie!")
print(f"测试: 'I love this movie!' -> {result}")

print("\n环境搭建成功!")
```

运行:
```bash
python test_setup.py
```

预期输出:
```
GPU 检查
CUDA available: True
GPU: NVIDIA GeForce RTX 5070 Ti
VRAM: 16.0 GB

模型加载测试
加载 GPT-2...
模型参数量: 124.4M

加载情感分析模型...
测试: 'I love this movie!' -> [{'label': 'POSITIVE', 'score': 0.999...}]

环境搭建成功!
```

---

## 第2步：理解 LLM 生成过程

### 2.1 GPT-2 生成的本质

创建 `understand_generation.py`:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载模型
model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# 输入文本
prompt = "The movie was"
inputs = tokenizer(prompt, return_tensors="pt")

print("=" * 50)
print("理解 GPT-2 生成过程")
print("=" * 50)

# 1. Token 化
print(f"\n1. 输入文本: '{prompt}'")
print(f"   Token IDs: {inputs['input_ids'].tolist()}")
print(f"   Tokens: {tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])}")

# 2. 前向传播，获取 logits
with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits  # [batch, seq_len, vocab_size]

print(f"\n2. 输出 logits 形状: {logits.shape}")
print(f"   [batch_size, sequence_length, vocab_size]")
print(f"   词汇表大小: {logits.shape[-1]}")

# 3. 获取下一个 token 的概率分布
next_token_logits = logits[0, -1, :]  # 最后一个位置的 logits
probs = torch.softmax(next_token_logits, dim=-1)

print(f"\n3. 下一个 token 的概率分布:")
top_k = 10
top_probs, top_indices = torch.topk(probs, top_k)
for i, (prob, idx) in enumerate(zip(top_probs, top_indices)):
    token = tokenizer.decode([idx])
    print(f"   {i+1}. '{token}' -> {prob.item():.4f}")

# 4. 采样动作（选择下一个 token）
print(f"\n4. 采样过程（类似 Actor 的 get_action）:")
dist = torch.distributions.Categorical(probs)
sampled_token = dist.sample()
log_prob = dist.log_prob(sampled_token)
print(f"   采样的 token ID: {sampled_token.item()}")
print(f"   采样的 token: '{tokenizer.decode([sampled_token])}'")
print(f"   Log probability: {log_prob.item():.4f}")

# 5. 关键对比
print(f"\n5. 关键理解:")
print(f"   - 状态 (State): 当前的 token 序列 '{prompt}'")
print(f"   - 动作 (Action): 选择下一个 token '{tokenizer.decode([sampled_token])}'")
print(f"   - 策略 π(a|s): GPT-2 输出的概率分布")
print(f"   - log π(a|s): {log_prob.item():.4f}")
```

运行:
```bash
python understand_generation.py
```

### 2.2 关键理解

```
CartPole:
  state  = [0.02, 0.01, -0.03, 0.02]  # 4个数字
  action = 0 或 1                      # 2选1
  π(a|s) = Actor 网络输出的概率

LLM:
  state  = [464, 3807, 373]            # "The movie was" 的 token IDs
  action = 922                         # 下一个 token ID (比如 " great")
  π(a|s) = GPT-2 输出的 softmax 概率
```

---

## 第3步：实现奖励函数

### 3.1 情感奖励模型

创建 `reward_model.py`:

```python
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
    ]

    print("=" * 60)
    print("情感奖励测试")
    print("=" * 60)

    rewards = reward_model.get_reward(test_texts)

    for text, reward in zip(test_texts, rewards):
        emoji = "+" if reward > 0 else "-"
        print(f"[{emoji}] Reward: {reward.item():+.4f} | {text}")
```

运行:
```bash
python reward_model.py
```

预期输出:
```
情感奖励测试
============================================================
[+] Reward: +0.9998 | I love this movie! It was amazing!
[-] Reward: -0.9997 | This is the worst movie I have ever seen.
[+] Reward: +0.9234 | The weather is nice today.
[-] Reward: -0.9876 | I hate everything about this.
[+] Reward: +0.9999 | What a wonderful experience!
```

---

## 第4步：实现 PPO 核心组件

### 4.1 值函数头 (Value Head / Critic)

创建 `value_head.py`:

```python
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
```

运行:
```bash
python value_head.py
```

### 4.2 PPO 模型 (Policy Model + Value Head)

创建 `ppo_model.py`:

```python
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from value_head import ValueHead


class PPOModel(nn.Module):
    """
    PPO 策略模型

    包含:
    - GPT-2 (策略网络 / Actor / Policy Model)  → 要训练
    - ValueHead (值函数网络 / Critic)          → 要训练

    不包含:
    - Reference Model  → 单独管理（冻结）
    - Reward Model      → 单独管理（冻结）
    """

    def __init__(self, model_name="gpt2", device="cuda"):
        super().__init__()

        # 加载 GPT-2 作为 Policy Model
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # 添加值函数头
        hidden_size = self.model.config.n_embd  # 768 for GPT-2
        self.value_head = ValueHead(hidden_size)

        self.device = device
        self.to(device)

    def forward(self, input_ids, attention_mask=None):
        """
        前向传播

        返回:
            logits: [batch, seq_len, vocab_size]  下一个 token 的 logits
            values: [batch, seq_len]              每个位置的状态价值 V(s)
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )

        logits = outputs.logits
        hidden_states = outputs.hidden_states[-1]  # 最后一层 hidden state
        values = self.value_head(hidden_states)

        return logits, values

    @torch.no_grad()
    def generate_with_logprobs(self, prompt, max_new_tokens=20):
        """
        生成文本并记录每步的 log_prob 和 value
        这是 PPO 的 Rollout 阶段

        返回 dict 包含:
            - generated_ids: 生成的 token ID 列表
            - log_probs:     每步采样的 log π(a|s)
            - values:        每步的 V(s)
            - full_text:     完整文本（prompt + 生成）
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"]

        generated_ids = []
        log_probs = []
        values = []

        for _ in range(max_new_tokens):
            logits, value = self.forward(input_ids)

            # 最后一个位置 → 下一个 token 的分布
            next_token_logits = logits[0, -1, :]
            probs = torch.softmax(next_token_logits, dim=-1)

            # 采样（就是 Actor 的 get_action）
            dist = torch.distributions.Categorical(probs)
            next_token = dist.sample()
            log_prob = dist.log_prob(next_token)

            # 记录
            generated_ids.append(next_token.item())
            log_probs.append(log_prob.item())
            values.append(value[0, -1].item())  # 最后一个位置的 V(s)

            # 把新 token 接到序列后面
            input_ids = torch.cat([
                input_ids,
                next_token.unsqueeze(0).unsqueeze(0)
            ], dim=1)

            # 遇到 EOS 停止
            if next_token.item() == self.tokenizer.eos_token_id:
                break

        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        full_text = prompt + generated_text

        return {
            "prompt": prompt,
            "generated_text": generated_text,
            "full_text": full_text,
            "generated_ids": generated_ids,
            "log_probs": log_probs,
            "values": values,
        }


# 测试
if __name__ == "__main__":
    print("加载 PPO 模型...")
    ppo_model = PPOModel(device="cuda")

    print("\n生成测试:")
    result = ppo_model.generate_with_logprobs(
        prompt="The weather today is",
        max_new_tokens=15
    )

    print(f"Prompt:    {result['prompt']}")
    print(f"Generated: {result['generated_text']}")
    print(f"Full text: {result['full_text']}")
    print(f"Log probs: {[f'{x:.3f}' for x in result['log_probs'][:5]]}...")
    print(f"Values:    {[f'{x:.3f}' for x in result['values'][:5]]}...")
```

运行:
```bash
python ppo_model.py
```

### 4.3 Reference Model (新增)

创建 `reference_model.py`:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class ReferenceModel:
    """
    Reference Model (参考模型)

    是 Policy Model 训练前的副本，完全冻结
    用于计算 KL 散度，防止 Policy 偏离太远

    对应 RLHF 流程:
        r = r_t - β × KL(π_θ || π_ref)
                       ↑
                  这里就用它来算
    """

    def __init__(self, model_name="gpt2", device="cuda"):
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.device = device
        self.model.to(device)
        self.model.eval()  # 永远是 eval 模式

        # 冻结所有参数
        for param in self.model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def get_log_probs(self, input_ids, attention_mask=None):
        """
        计算序列中每个 token 的 log 概率

        参数:
            input_ids: [batch, seq_len]

        返回:
            log_probs: [batch, seq_len-1]  每个位置预测下一个 token 的 log 概率
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        logits = outputs.logits  # [batch, seq_len, vocab_size]

        # softmax → 概率分布
        log_probs_all = torch.log_softmax(logits, dim=-1)  # [batch, seq_len, vocab_size]

        # 取实际出现的 token 的概率
        # input_ids[:, 1:] 是"下一个 token"（位置偏移1）
        next_token_ids = input_ids[:, 1:].unsqueeze(-1)  # [batch, seq_len-1, 1]
        log_probs = log_probs_all[:, :-1, :].gather(2, next_token_ids).squeeze(-1)
        # log_probs: [batch, seq_len-1]

        return log_probs


# 测试
if __name__ == "__main__":
    print("加载 Reference Model...")
    ref_model = ReferenceModel(device="cuda")

    # 测试 log prob 计算
    tokenizer = ref_model.tokenizer
    text = "The movie was great"
    input_ids = tokenizer(text, return_tensors="pt")["input_ids"].to("cuda")

    log_probs = ref_model.get_log_probs(input_ids)

    print(f"文本: '{text}'")
    print(f"Token IDs: {input_ids[0].tolist()}")
    print(f"Log probs shape: {log_probs.shape}")
    print(f"Log probs: {log_probs[0].tolist()}")
    print(f"\n逐 token 解读:")
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    for i in range(len(tokens) - 1):
        print(f"  '{tokens[i]}' → '{tokens[i+1]}': log_prob = {log_probs[0][i].item():.4f}")
```

运行:
```bash
python reference_model.py
```

---

## 第5步：KL 散度计算

创建 `kl_divergence.py`:

```python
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
```

运行:
```bash
python kl_divergence.py
```

---

## 第6步：完整 PPO 训练循环

### 核心理论回顾

在写代码之前，先回顾完整的流程:

```
prompt → Policy Model → output o
                            ↓
              ┌─────────────┼──────────────┐
              ↓             ↓              ↓
        Reference Model  Reward Model   Value Model
              ↓             ↓              ↓
             KL            r_t          V(s_t), V(s_{t+1})
              ↓             ↓              ↓
              └─────────────┼──────────────┘
                            ↓
                r = r_t - β × KL          ← 修正奖励
                            ↓
                δ_t = r + γV(s_{t+1}) - V(s_t)   ← TD error
                            ↓
                A_GAE = δ_t + γλA_{t+1}   ← GAE 递推
                            ↓
                     ┌──────┴──────┐
                     ↓             ↓
                Actor Loss    Critic Loss
                (PPO-Clip)    (MSE)
                     ↓             ↓
                     └──────┬──────┘
                            ↓
            L = L_actor + c₁×L_critic - c₂×H(π)
                            ↓
                    Backpropagation
                            ↓
                  更新 Policy Model (θ)
                  更新 Value Head (ψ)
```

### 创建 `train.py`

```python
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
    "beta": 0.1,            # KL 惩罚系数
    "c1": 0.5,              # Critic loss 权重
    "c2": 0.01,             # 熵正则权重

    # 训练参数
    "num_iterations": 100,          # 外循环次数
    "samples_per_iteration": 16,    # 每轮生成多少个样本
    "ppo_epochs": 4,                # 每批数据更新次数（内循环）
    "learning_rate": 1e-5,          # 学习率
    "weight_decay": 0.01,           # AdamW 权重衰减
    "max_grad_norm": 0.5,           # 梯度裁剪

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


# ========== GAE 计算 ==========
def compute_gae(rewards, values, gamma=0.99, lam=0.95):
    """
    计算 GAE

    注意: 在 LLM 场景中，每个 sample 是一个独立的 episode
    所以每个 sample 单独计算 GAE

    参数:
        rewards: [seq_len]  每步奖励
        values:  [seq_len]  每步 V(s)
        gamma:   折扣因子
        lam:     GAE lambda

    返回:
        advantages: [seq_len]  优势函数
        returns:    [seq_len]  回报 R_t = A_t + V(s_t)
    """
    T = len(rewards)
    advantages = torch.zeros(T)
    gae = 0.0

    for t in reversed(range(T)):
        # 最后一步没有下一步的价值
        next_value = values[t + 1] if t < T - 1 else 0.0

        # TD error: δ_t = r_t + γV(s_{t+1}) - V(s_t)
        delta = rewards[t] + gamma * next_value - values[t]

        # 最后一步不累加之前的 GAE
        if t == T - 1:
            gae = delta
        else:
            # GAE 递推: A_t = δ_t + γλA_{t+1}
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

    # ===== 记录 =====
    history = {
        "reward":      [],   # 原始奖励
        "reward_pen":  [],   # KL 惩罚后的奖励
        "kl":          [],   # KL 散度
        "actor_loss":  [],
        "critic_loss": [],
        "entropy":     [],
        "ratio":       [],
    }

    print("开始训练...")
    print("=" * 60)

    # ===== 外循环 =====
    for iteration in range(hp["num_iterations"]):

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

            # 修正奖励: r = r_t - β × KL
            penalized_reward = compute_penalized_reward(raw_reward, kl, hp["beta"])

            all_samples.append({
                **result,
                "raw_reward":      raw_reward,
                "kl":              kl,
                "penalized_reward": penalized_reward,
                "input_ids":       input_ids,
            })

        # ============================================================
        # Phase 2: 计算 GAE Advantage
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
        # Phase 3: PPO 更新（内循环，多次更新同一批数据）
        # ============================================================
        iter_actor_loss  = 0.0
        iter_critic_loss = 0.0
        iter_entropy     = 0.0
        iter_ratio       = 0.0
        update_count     = 0

        for epoch in range(hp["ppo_epochs"]):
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

                # ----- 重要性权重 r_t = π_new / π_old -----
                ratio = torch.exp(new_log_probs - old_log_probs)  # [gen_len]

                # ----- Advantage 和 Returns -----
                advantages = sample["advantages"][:min_len].to(device)
                returns    = sample["returns"][:min_len].to(device)

                # 标准化 advantages
                if len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # ============================================================
                # PPO-Clip Actor Loss
                # L_actor = -min(r_t * A, clip(r_t, 1-ε, 1+ε) * A)
                # ============================================================
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - hp["epsilon"], 1 + hp["epsilon"]) * advantages
                actor_loss = -torch.min(surr1, surr2).mean()

                # ============================================================
                # Critic Loss (MSE)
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

        # 每 10 步打印一次
        if (iteration + 1) % 10 == 0:
            print(f"\n[Iter {iteration+1:4d}]")
            print(f"  Raw Reward:    {avg_raw_reward:+.4f}")
            print(f"  KL:            {avg_kl:.4f}")
            print(f"  Pen Reward:    {avg_pen_reward:+.4f}")
            print(f"  Actor Loss:    {iter_actor_loss / max(update_count,1):.4f}")
            print(f"  Critic Loss:   {iter_critic_loss / max(update_count,1):.4f}")
            print(f"  Ratio:         {iter_ratio / max(update_count,1):.3f}")

            # 展示一个样本
            sample = all_samples[0]
            print(f"  Sample: '{sample['full_text'][:70]}...'")

    # 保存
    torch.save(history, "training_history.pt")
    print("\n训练完成! history 已保存到 training_history.pt")
    return history


if __name__ == "__main__":
    history = train()
```

运行:
```bash
python train.py
```

预期输出:
```
使用设备: cuda
加载 Policy Model...
加载 Reference Model (冻结)...
加载 Reward Model (冻结)...
开始训练...

[Iter   10]
  Raw Reward:    +0.xxxx
  KL:            0.00xx       ← 开始时很小
  Pen Reward:    +0.xxxx
  Actor Loss:    x.xxxx
  Critic Loss:   x.xxxx
  Ratio:         ~1.0         ← 开始时接近 1
  Sample: 'The movie was ...'

[Iter   20]
  Raw Reward:    +0.xxxx      ← 逐渐增加
  KL:            0.0xxx       ← 慢慢增大
  ...

...

[Iter  100]
  Raw Reward:    +0.8xxx      ← 理想情况接近 +1
  KL:            0.xxx        ← 被控制在合理范围
  ...
```

---

## 第7步：可视化

创建 `plot.py`:

```python
import torch
import matplotlib.pyplot as plt

history = torch.load("training_history.pt", weights_only=False)

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("LLM PPO Training — Sentiment Control (GPT-2)", fontsize=14)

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
axes[0, 1].set_title("Penalized Reward (r - beta*KL)")
axes[0, 1].set_ylabel("Reward")
axes[0, 1].grid(True)

# 3. KL Divergence
axes[0, 2].plot(iterations, history["kl"], color="red")
axes[0, 2].set_title("KL Divergence (Policy vs Ref)")
axes[0, 2].set_ylabel("KL")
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

plt.tight_layout()
plt.savefig("llm_ppo_training.png", dpi=150, bbox_inches="tight")
plt.show()
print("图表已保存到 llm_ppo_training.png")
```

运行:
```bash
python plot.py
```

---

## 文件结构

```
~/llm_ppo_project/
├── test_setup.py              # 第1步：环境测试
├── understand_generation.py   # 第2步：理解 LLM 生成
├── reward_model.py            # 第3步：情感奖励模型（冻结）
├── value_head.py              # 第4步：值函数头
├── ppo_model.py               # 第4步：Policy Model + ValueHead
├── reference_model.py         # 第4步：Reference Model（冻结）★新增
├── kl_divergence.py           # 第5步：KL 散度计算          ★新增
├── train.py                   # 第6步：完整 PPO 训练循环     ★修复
├── plot.py                    # 第7步：可视化              ★修复
└── training_history.pt        # 训练记录（自动生成）
```

---

## 监控指标说明

| 指标 | 正常范围 | 异常信号 | 如何调整 |
|------|---------|---------|---------|
| Raw Reward | 逐渐 → +1 | 不变或下降 | 检查 Policy 是否在更新 |
| KL | 慢慢增大，但不要太大 | 急剧增大 | 增大 beta (0.1 → 0.5) |
| Pen Reward | Raw Reward - beta*KL | 一直是负数 | 减小 beta |
| Actor Loss | 波动但稳定 | 急剧增大 | 减小学习率 |
| Critic Loss | 逐渐下降 | 不下降 | 增大 c1 |
| Ratio | 在 [0.8, 1.2] 附近 | 经常超出 | 减小 epsilon 或 ppo_epochs |

---

## 常见问题

### 问题1: 显存不足
```
解决:
- 减小 samples_per_iteration (16 → 8)
- 减小 max_new_tokens (20 → 10)
- 确认 Reference Model 冻结（不存储梯度）
```

### 问题2: Raw Reward 不增加
```
检查:
1. Policy Model 的参数是否在更新？
2. Reward Model 输出是否正常？
3. 学习率是否太小？(试试 5e-5)
```

### 问题3: KL 急剧增大（生成质量崩溃）
```
原因: Policy 偏离 Reference 太远，开始生成乱七八糟的词骗 Reward Model
解决:
1. 增大 beta (0.1 → 0.3 或 0.5)
2. 减小学习率
3. 减小 ppo_epochs (4 → 2)
```

### 问题4: 生成重复词
```
原因: Entropy 太低，Policy 过于确定
解决: 增大 c2 (0.01 → 0.05)，加强熵正则
```

---

## 预期效果

训练前 (GPT-2 原始):
```
Prompt: "The movie was"
Output: "The movie was a bit boring, but I didn't mind..."
Raw Reward: -0.3x
KL: 0.0
```

训练后:
```
Prompt: "The movie was"
Output: "The movie was absolutely wonderful and amazing!"
Raw Reward: +0.9x
KL: 0.0x ~ 0.1x    ← 被 KL 惩罚控制，不会太大
```

---

**执行顺序: 第1步 → 第2步 → ... → 第7步，按顺序走！**