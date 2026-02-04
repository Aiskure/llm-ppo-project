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