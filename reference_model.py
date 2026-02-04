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
