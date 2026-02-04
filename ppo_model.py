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
