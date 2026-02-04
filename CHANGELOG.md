# LLM PPO 项目修改记录

## 项目概述
使用 PPO (Proximal Policy Optimization) 算法对 GPT-2 进行情感控制的强化学习微调。

## 初始问题（第一版）

### 训练崩溃现象
1. **KL 散度失控**：从 0 飙升到 0.5+，策略严重偏离参考模型
2. **Importance Ratio 爆炸**：飙到 100-400，远超正常范围 [0.8, 1.2]
3. **Actor Loss 异常**：出现 300+ 的极端峰值
4. **Reward 无改善**：100 次迭代后仍在 -0.5 到 +0.3 震荡

### 根本原因
- Old log probs 更新不及时（多次 epoch 后过时）
- 逐样本更新导致策略快速漂移
- 稀疏奖励信号（只在最后一步给奖励）
- Advantage 归一化不当

---

## 第一轮改进

### 修改内容
1. **减少 PPO Epochs**：`ppo_epochs: 2 → 1`
2. **Batch 级别 Advantage 归一化**：在所有样本上统一归一化
3. **增强 Ratio Clipping**：添加硬限制 `[0.5, 2.0]`
4. **降低学习率**：`learning_rate: 5e-6 → 2e-6`
5. **增强梯度裁剪**：`max_grad_norm: 0.5 → 0.1`

### 效果
✅ **Importance Ratio**：稳定在 0.8-1.2（完美）  
✅ **Actor Loss**：稳定在 -1.5 到 +1.0（正常）  
✅ **Raw Reward**：从均值 -0.2 提升到 +0.2  
⚠️ **KL 散度**：仍持续增长到 0.5+

---

## 第二轮改进：自适应 KL 惩罚

### 修改内容
1. **引入自适应 β**：
   - 初始值：`beta_init: 0.3 → 0.1`
   - 目标 KL：`target_kl: 0.02`
   - 调整因子：`beta_adapt_rate: 1.5`
   - β 范围：`[0.01, 10.0]`
   
2. **增加训练量**：`num_iterations: 100 → 200`
3. **增加样本数**：`samples_per_iteration: 12 → 16`

### 效果
✅ **KL 后期稳定**：后半段在 0.05-0.15 之间  
❌ **β 爆炸**：从 0.3 飙到 10+（对数刻度）  
❌ **Penalized Reward**：变成 -1.5（惩罚过重）  
❌ **Target KL 太严**：0.02 对 LLM 太苛刻

---

## 第三轮改进：调整自适应参数

### 修改内容
1. **放宽 Target KL**：`target_kl: 0.02 → 0.1`
2. **降低初始 β**：`beta_init: 0.3 → 0.1`
3. **降低调整速率**：`beta_adapt_rate: 1.5 → 1.2`
4. **降低 β 上限**：`beta_max: 10.0 → 1.0`

### 最终结果
⚠️ **KL 仍未控制住**：继续增长到 0.2-0.3  
💡 **结论**：需要更激进的方案（KL Early Stopping）

---

## 核心学习点

### PPO 稳定性的关键
1. **Importance Ratio 控制**是 PPO 的核心
2. **Batch 归一化**比单样本归一化更稳定
3. **梯度裁剪**对防止训练崩溃至关重要

### KL 散度控制的挑战
1. **仅靠惩罚不够**：β 需要非常大才能压制 KL
2. **惩罚过重副作用**：模型变得过度保守，不敢探索
3. **Target KL 需谨慎**：LLM 的 KL 很难降到 0.02 以下
4. **可能需要硬约束**：Early stopping 或 Trust Region

### 模型架构设计
1. **Policy + Value Head**：共享特征比独立网络高效
2. **Reference Model**：必须冻结，用于计算 KL
3. **Reward Model**：情感分析模型作为奖励信号

---

## 技术栈
- **模型**：GPT-2, DistilBERT (Sentiment)
- **框架**：PyTorch, Transformers
- **算法**：PPO-Clip, GAE (Generalized Advantage Estimation)
- **优化器**：AdamW with warmup

---

## 文件说明
- `train.py`：主训练脚本
- `ppo_model.py`：Policy Model + Value Head
- `reference_model.py`：冻结的参考模型
- `reward_model.py`：情感奖励模型
- `value_head.py`：值函数网络
- `kl_divergence.py`：KL 散度计算
- `plot.py`：可视化训练曲线

---

**最后更新**：2026-02-04
