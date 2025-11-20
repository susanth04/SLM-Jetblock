# JetBlock-Enhanced Language Model Fine-tuning on SQuAD

## Project Overview

This project implements and compares **JetBlock**, a novel attention mechanism enhancement inspired by NVIDIA's research, with standard transformer attention for fine-tuning the OPT-1.3B language model on the Stanford Question Answering Dataset (SQuAD). The project uses Parameter-Efficient Fine-Tuning (PEFT) with LoRA to efficiently adapt the large language model for question-answering tasks.

**Inspiration**: This implementation is inspired by NVIDIA's JetBlock paper, which introduces efficient attention mechanisms combining linear attention and dynamic convolutions for enhanced transformer performance.

## Key Features

- **JetBlock Attention Module**: Custom attention mechanism combining:
  - Linear attention for efficient computation
  - Dynamic 1D convolution for local pattern capture
  - Fusion with original self-attention for enhanced performance
  
- **8-bit Quantization**: Memory-efficient training using BitsAndBytes
- **LoRA (Low-Rank Adaptation)**: Parameter-efficient fine-tuning technique
- **SQuAD Dataset**: Training on 30,000 samples from the SQuAD dataset
- **Comparative Analysis**: Side-by-side comparison of JetBlock vs. baseline OPT-1.3B

## Architecture Components

### JetBlock Module

The JetBlock consists of three main components:

1. **LinearAttention**: Implements efficient linear attention mechanism with multi-head support
2. **DynamicConv1d**: Adaptive 1D convolution with dynamically generated kernels
3. **JetBlockAttention**: Fusion layer that combines original attention with linear attention and dynamic convolution

### Model Configuration

- **Base Model**: Facebook OPT-1.3B
- **LoRA Configuration**:
  - Rank (r): 16
  - Alpha: 32
  - Target modules: `q_proj`, `v_proj`
  - Dropout: 0.05

- **Training Configuration**:
  - Batch size: 4
  - Gradient accumulation steps: 8
  - Epochs: 2
  - Learning rate: 5e-5
  - Max sequence length: 64
  - Training samples: 30,000

## Dataset

The project uses the **SQuAD (Stanford Question Answering Dataset)**, formatted as:
```
Context: [passage text]
Question: [question text]
Answer: [answer text]
```

- **Training set**: 30,000 samples (randomly sampled from full SQuAD training set)
- **Validation set**: Full SQuAD validation split

## Installation

Install required dependencies:

```bash
pip install transformers datasets accelerate bitsandbytes peft tqdm torch
```

### Required Libraries

- `transformers`: Hugging Face Transformers library
- `datasets`: Hugging Face Datasets library
- `accelerate`: Training acceleration
- `bitsandbytes`: 8-bit quantization support
- `peft`: Parameter-Efficient Fine-Tuning
- `torch`: PyTorch deep learning framework
- `tqdm`: Progress bars

## Usage

### Training with JetBlock

The notebook includes two main experiments:

1. **JetBlock-Enhanced Training** (Cell 9):
```python
main_jetblock_30k()
```
Trains OPT-1.3B with JetBlock attention enhancement on 30K SQuAD samples.

2. **Baseline Training** (Cell 10):
```python
main_plain_30k()
```
Trains standard OPT-1.3B (no JetBlock) on 30K SQuAD samples for comparison.

### Output Directories

- JetBlock model: `./models/jetblock_opt1.3b_lora_30k/`
- Baseline model: `./models/plain_opt1.3b_lora_30k/`

## Evaluation

The project includes quick perplexity-based evaluation on the validation set:
- Computes validation loss across the full validation set
- Reports perplexity as the primary metric

## Technical Details

### Memory Optimization

- **8-bit quantization**: Reduces memory footprint by ~50%
- **LoRA**: Only trains ~0.1% of total parameters
- **Gradient accumulation**: Effective batch size of 32 (4 × 8)
- **FP16 training**: Mixed precision for faster computation

### JetBlock Fusion

The fusion ratio (default 0.5) controls the balance between:
- Linear attention output (efficient global context)
- Dynamic convolution output (local pattern recognition)

Formula: `fused_output = fusion_ratio × linear_attn + (1 - fusion_ratio) × dynamic_conv`

## Project Structure

```
SLM-IDP/
├── SLM-squad(30k)samples.ipynb   # Main training notebook
├── README.md                      # This file
└── models/                        # Output directory (created during training)
    ├── jetblock_opt1.3b_lora_30k/
    └── plain_opt1.3b_lora_30k/
```

## Expected Outcomes

The project aims to demonstrate:
1. JetBlock's ability to enhance attention mechanisms in large language models
2. Efficient fine-tuning of 1.3B parameter models on consumer hardware
3. Performance comparison between enhanced and baseline architectures
4. Practical application of PEFT techniques (LoRA) for resource-constrained training

## Hardware Requirements

- **GPU**: CUDA-compatible GPU with at least 12GB VRAM (recommended: 16GB+)
- **RAM**: 16GB+ system memory
- **Storage**: ~10GB for model checkpoints

## References

- [NVIDIA JetBlock: Efficient Attention Mechanisms for Transformers](https://www.nvidia.com) *(Inspiration for this implementation)*
- [OPT: Open Pre-trained Transformer Language Models](https://arxiv.org/abs/2205.01068)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250)

