# 🦙🚀 JetBlock + LLaMA 2 (1B) Fine-Tuning Pipeline

**Specialized Legal Model (SLM) Fine-Tuning on Clustered LexFact Dataset**

This project implements a complete fine-tuning pipeline for **meta-llama/Llama-2-1b-hf** enhanced with the **JetBlock** architecture for efficient legal question answering.

---

## 📋 Overview

### What is JetBlock?

JetBlock is a hybrid attention mechanism that combines:
- **Linear Attention**: O(n) complexity for efficient global context modeling
- **Dynamic Convolution**: Position-dependent kernels for local feature extraction
- **Adaptive Fusion**: Gated mechanism to balance global and local information

### Architecture

```
LLaMA 2 (1B) Base Model
├── Layer 0: Standard Transformer
├── Layer 1: Standard Transformer
├── Layer 2: Standard Transformer + JetBlock ✨
├── Layer 3: Standard Transformer
├── Layer 4: Standard Transformer + JetBlock ✨
├── ...
└── Layer 16: Standard Transformer + JetBlock ✨
```

JetBlock is injected into **every 2nd layer** (layers 2, 4, 6, 8, 10, 12, 14, 16).

---

## 🗂️ Dataset Structure

The **LexFact dataset** is hierarchically clustered into:
- **8 top-level clusters** (cluster 0-7): Grouped by jurisdiction/legal domain
- **Sub-clusters within each**: Further specialization by act type or legal category

**Data Format:**
```json
{
  "qid": "Q168025",
  "question": "To what jurisdiction the \"Rehabilitation Act of 1973\" applies?",
  "object_label": "United States of America",
  "top_cluster": 7,
  "sub_cluster": 2,
  ...
}
```

**Training Format:**
```
Question: {question}
Answer: {object_label}
```

---

## 🚀 Quick Start

### 1. Installation

```cmd
cd C:\Users\susan\OneDrive\Desktop\SLM\LLama2-1b
pip install -r requirements.txt
```

**Key Dependencies:**
- PyTorch 2.0+
- Transformers 4.35+
- Accelerate
- CUDA (for GPU training)

### 2. Train All Clusters

```cmd
python jetblock_llama_trainer.py
```

This will:
1. Load `meta-llama/Llama-2-1b-hf`
2. Inject JetBlock into specified layers
3. Train 8 separate models (one per cluster)
4. Save models to `models/jetblock_llama/cluster_{0-7}/`
5. Generate training summary JSON

**Expected Runtime:** 
- ~2-4 hours per cluster on NVIDIA RTX 3090
- ~16-32 hours total for all 8 clusters

### 3. Evaluate Models

```cmd
python evaluate_models.py
```

Generates:
- `evaluation_results.json`: Per-cluster metrics
- `evaluation_plots.png`: Visualization charts
- Console summary table

### 4. Inference

**Single Question:**
```cmd
python inference.py --cluster 0 --question "To what jurisdiction does the Clean Air Act apply?"
```

**Batch Inference:**
```python
from inference import JetBlockInference

inferencer = JetBlockInference("models/jetblock_llama/cluster_0")
questions = [
    "To what jurisdiction does the Clean Air Act apply?",
    "What is the legal basis for privacy rights?"
]
answers = inferencer.batch_inference(questions)
```

---

## 📊 Training Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Base Model** | `meta-llama/Llama-2-1b-hf` | Pre-trained LLaMA 2 (1B) |
| **JetBlock Layers** | `[2,4,6,8,10,12,14,16]` | Every 2nd layer |
| **Learning Rate** | `5e-5` | AdamW optimizer |
| **Epochs** | `3` | Per cluster |
| **Batch Size** | `4` | Per device |
| **Gradient Accumulation** | `8` | Effective batch size: 32 |
| **Warmup Steps** | `100` | Linear warmup |
| **Max Sequence Length** | `128` | Tokens |
| **FP16** | `True` | Mixed precision training |
| **Device Map** | `auto` | Multi-GPU support |

---

## 📁 Project Structure

```
LLama2-1b/
├── jetblock_llama_trainer.py    # Main training pipeline
├── inference.py                  # Inference script
├── evaluate_models.py            # Evaluation & analysis
├── requirements.txt              # Dependencies
├── README.md                     # This file
├── config.json                   # Configuration (optional)
└── models/
    └── jetblock_llama/
        ├── cluster_0/            # UK jurisdiction model
        │   ├── pytorch_model.bin
        │   ├── config.json
        │   └── tokenizer files...
        ├── cluster_1/            # US jurisdiction model
        ├── cluster_2/
        ├── ...
        ├── cluster_7/
        ├── training_summary.json
        ├── evaluation_results.json
        └── evaluation_plots.png
```

---

## 🧩 Core Components

### 1. `LinearAttention` (O(n) Attention)

```python
# Traditional attention: O(n²)
scores = Q @ K.T → softmax → @ V

# Linear attention: O(n)
KV = K.T @ V          # d×d matrix
output = Q @ KV       # n×d × d×d = n×d
```

**Advantages:**
- Linear complexity for long sequences
- Maintains global context
- Memory efficient

### 2. `DynamicConvolution` (Adaptive Local Modeling)

```python
# Position-dependent kernels
weights = softmax(W_linear(x))    # [B, L, H, K]
output = DynamicConv(x, weights)
```

**Advantages:**
- Captures local patterns
- Adaptive receptive field
- Complements global attention

### 3. `JetBlockAttention` (Fusion Layer)

```python
attn_out = LinearAttention(x)
conv_out = DynamicConvolution(x)
gate = sigmoid(W_gate([attn_out, conv_out]))
output = gate * attn_out + (1 - gate) * conv_out
```

**Advantages:**
- Best of both worlds
- Learnable fusion weights
- Task-adaptive balance

---

## 🎯 Cluster Specialization

Each cluster learns a specialized legal domain:

| Cluster | Primary Jurisdiction | Example Acts |
|---------|---------------------|--------------|
| **0** | United Kingdom | Transport Act, Insolvency Act |
| **1** | European Union | GDPR, Competition Law |
| **2** | Commonwealth | Australian/Canadian Acts |
| **3** | International | UN Conventions, Treaties |
| **4** | US Federal | Clean Air Act, Civil Rights Act |
| **5** | US State | State Constitutions, Codes |
| **6** | Asian Pacific | Singapore, Malaysia Acts |
| **7** | Multi-jurisdictional | Cross-border regulations |

*(Actual distributions may vary based on clustering algorithm)*

---

## 📈 Expected Results

### Performance Metrics

Based on similar architectures, expected results:

| Metric | Target | Notes |
|--------|--------|-------|
| **Average Perplexity** | 15-25 | Lower is better |
| **Training Loss** | 2.5-3.5 | Per cluster |
| **Validation Loss** | 2.7-3.7 | Slight overfitting expected |
| **Inference Speed** | 20-30 tok/s | On RTX 3090 |

### Cluster-Specific Performance

Some clusters may perform better due to:
- ✅ More training examples
- ✅ Higher data quality
- ✅ More homogeneous legal concepts

---

## 🔧 Customization

### Modify Training Parameters

Edit `jetblock_llama_trainer.py`:

```python
CONFIG = {
    'num_epochs': 5,              # Increase epochs
    'learning_rate': 3e-5,        # Lower learning rate
    'batch_size': 8,              # Larger batches
    'max_length': 256,            # Longer sequences
    'layer_indices': [1,3,5,7],   # Different injection pattern
}
```

### Change JetBlock Architecture

```python
# Adjust attention heads
jetblock = JetBlockAttention(
    hidden_size=2048,
    num_heads=16,        # More heads
    kernel_size=5,       # Larger kernel
    fusion_weight=0.7    # Bias toward attention
)
```

### Use Different Base Model

```python
# Use larger LLaMA
base_model_name = "meta-llama/Llama-2-7b-hf"  # 7B parameters

# Or use different architecture
base_model_name = "EleutherAI/gpt-neo-2.7B"
```

---

## 🐛 Troubleshooting

### CUDA Out of Memory

```python
# Reduce batch size
batch_size = 2
gradient_accumulation_steps = 16

# Or enable gradient checkpointing
model.gradient_checkpointing_enable()
```

### Model Loading Errors

```cmd
# Ensure you have access to LLaMA 2
huggingface-cli login

# Accept LLaMA 2 license at:
# https://huggingface.co/meta-llama/Llama-2-1b-hf
```

### Slow Training

```python
# Enable optimizations
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')

# Use compiled model (PyTorch 2.0+)
model = torch.compile(model)
```

---

## 📚 References

### Papers

1. **Linear Transformers**: [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236)
2. **Dynamic Convolution**: [Pay Less Attention with Lightweight and Dynamic Convolutions](https://arxiv.org/abs/1901.10430)
3. **LLaMA**: [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)

### Resources

- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [PyTorch Documentation](https://pytorch.org/docs)
- [LexFact Dataset](https://github.com/Rajjaa/LexFact)

---

## 🤝 Contributing

To extend this pipeline:

1. **Add new JetBlock variants**: Modify `jetblock_llama_trainer.py`
2. **Implement ensemble inference**: Combine predictions from multiple clusters
3. **Add cluster router**: Automatically select best cluster for a given query
4. **Integrate LoRA/QLoRA**: For parameter-efficient fine-tuning

---

## 📝 License

This project uses:
- **LLaMA 2**: [LLaMA 2 License](https://ai.meta.com/llama/license/)
- **LexFact**: Check dataset license
- **Code**: MIT License

---

## 🎓 Citation

If you use this code, please cite:

```bibtex
@software{jetblock_llama_lexfact,
  title={JetBlock-Enhanced LLaMA for Legal Question Answering},
  author={Your Name},
  year={2025},
  url={https://github.com/Rajjaa/LexFact}
}
```

---

## 💡 Future Work

- [ ] Implement LoRA adapters for faster training
- [ ] Add cluster routing mechanism
- [ ] Multi-task learning across clusters
- [ ] Distill into smaller model
- [ ] Deploy as REST API
- [ ] Add web interface for demos
- [ ] Benchmark against baseline LLaMA
- [ ] Cross-cluster generalization tests

---

## ✨ Acknowledgments

- Meta AI for LLaMA 2
- Hugging Face for Transformers library
- LexFact dataset creators
- Linear Attention & Dynamic Convolution papers

---

**Happy Fine-Tuning! 🚀**

For questions or issues, please open a GitHub issue or contact the maintainers.
