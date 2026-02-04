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