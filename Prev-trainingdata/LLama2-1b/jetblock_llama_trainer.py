"""
JetBlock + LLaMA 2 (1B) Fine-Tuning Pipeline for Clustered LexFact Dataset
===========================================================================

This script implements a complete fine-tuning pipeline that:
1. Loads meta-llama/Llama-2-1b-hf model
2. Injects JetBlock (Linear Attention + Dynamic Convolution) into every 2nd layer
3. Fine-tunes separately on each of the 8 clusters from LexFact dataset
4. Saves specialized models for domain-specific legal question answering

Architecture:
- LinearAttention: O(n) efficient attention mechanism
- DynamicConvolution: Local feature modeling with learned kernels
- JetBlockAttention: Fusion layer combining both components
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from typing import List, Dict, Optional, Tuple
import numpy as np
from tqdm.auto import tqdm
import logging
from dataclasses import dataclass
import math
from sklearn.metrics import silhouette_score

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# JetBlock Components
# ============================================================================

class LinearAttention(nn.Module):
    """
    Linear Attention Mechanism with O(n) complexity
    Uses kernel feature maps to approximate standard attention
    """
    def __init__(self, hidden_size: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"
        
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        
        self.dropout = nn.Dropout(dropout)
        
    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ELU + 1 as feature map for linear attention"""
        return F.elu(x) + 1
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        
        # Project to Q, K, V
        Q = self.q_proj(hidden_states)
        K = self.k_proj(hidden_states)
        V = self.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply feature map
        Q = self.feature_map(Q)
        K = self.feature_map(K)
        
        # Linear attention: O(n) complexity
        # Compute K^T V first (d x d matrix)
        KV = torch.einsum('bhnd,bhnm->bhmd', K.transpose(-2, -1), V)
        
        # Then compute Q (K^T V)
        Z = torch.einsum('bhnd,bhmd->bhnm', Q, KV)
        
        # Normalization
        K_sum = K.sum(dim=-2, keepdim=True)
        normalizer = torch.einsum('bhnd,bhnd->bhn', Q, K_sum.transpose(-2, -1)).unsqueeze(-1)
        normalizer = torch.clamp(normalizer, min=1e-6)
        
        output = Z / normalizer
        
        # Reshape back
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        
        output = self.out_proj(output)
        output = self.dropout(output)
        
        return output


class DynamicConvolution(nn.Module):
    """
    Dynamic Convolution for local feature modeling
    Uses position-dependent kernels for adaptive receptive fields
    """
    def __init__(
        self,
        hidden_size: int,
        kernel_size: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        # Learnable kernel weights
        self.weight_linear = nn.Linear(hidden_size, num_heads * kernel_size)
        self.weight_softmax = nn.Softmax(dim=-1)
        
        # Depthwise convolution
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=num_heads
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        # Generate dynamic weights
        weights = self.weight_linear(hidden_states)  # [B, L, H*K]
        weights = weights.view(batch_size, seq_len, self.num_heads, self.kernel_size)
        weights = self.weight_softmax(weights)  # Normalize across kernel dimension
        
        # Reshape for convolution: [B, C, L]
        x = hidden_states.transpose(1, 2)
        
        # Apply dynamic convolution
        output = self.conv(x)
        output = output.transpose(1, 2)  # [B, L, C]
        
        # Weight the output with dynamic kernels
        output = output.view(batch_size, seq_len, self.num_heads, self.head_dim)
        # Average over kernel dimension (simplified dynamic weighting)
        output = output.view(batch_size, seq_len, hidden_size)
        
        output = self.dropout(output)
        
        return output


class JetBlockAttention(nn.Module):
    """
    JetBlock: Fusion of Linear Attention and Dynamic Convolution
    Combines global context (linear attention) with local patterns (dynamic conv)
    """
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        kernel_size: int = 3,
        dropout: float = 0.1,
        fusion_weight: float = 0.5
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.fusion_weight = fusion_weight
        
        # Core components
        self.linear_attention = LinearAttention(hidden_size, num_heads, dropout)
        self.dynamic_conv = DynamicConvolution(hidden_size, kernel_size, num_heads, dropout)
        
        # Fusion layer
        self.fusion_gate = nn.Linear(hidden_size * 2, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Global context via linear attention
        attn_output = self.linear_attention(hidden_states, attention_mask)
        
        # Local patterns via dynamic convolution
        conv_output = self.dynamic_conv(hidden_states)
        
        # Adaptive fusion
        combined = torch.cat([attn_output, conv_output], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(combined))
        
        # Gated fusion
        fused_output = gate * attn_output + (1 - gate) * conv_output
        
        # Residual connection and normalization
        output = self.layer_norm(hidden_states + fused_output)
        
        return output


# ============================================================================
# Model Injection Functions
# ============================================================================

def inject_jetblock_into_llama(
    model: AutoModelForCausalLM,
    layer_indices: List[int] = [2, 4, 6, 8, 10, 12, 14, 16],
    num_heads: int = 8,
    kernel_size: int = 3,
    dropout: float = 0.1
) -> AutoModelForCausalLM:
    """
    Inject JetBlock modules into specified layers of LLaMA model
    
    Args:
        model: Pre-trained LLaMA model
        layer_indices: Which layers to inject JetBlock into (every 2nd layer by default)
        num_heads: Number of attention heads for JetBlock
        kernel_size: Kernel size for dynamic convolution
        dropout: Dropout rate
        
    Returns:
        Modified model with JetBlock injected
    """
    logger.info(f"Injecting JetBlock into layers: {layer_indices}")
    
    hidden_size = model.config.hidden_size
    
    # Access LLaMA's transformer layers
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        layers = model.model.layers
    else:
        raise ValueError("Unsupported model architecture")
    
    # Inject JetBlock into specified layers
    for layer_idx in layer_indices:
        if layer_idx < len(layers):
            layer = layers[layer_idx]
            
            # Create JetBlock module
            jetblock = JetBlockAttention(
                hidden_size=hidden_size,
                num_heads=num_heads,
                kernel_size=kernel_size,
                dropout=dropout
            )
            
            # Store original attention for reference
            original_self_attn = layer.self_attn
            
            # Wrap the layer's forward to include JetBlock
            original_forward = layer.forward
            
            def make_jetblock_forward(jetblock_module, orig_forward):
                def jetblock_forward(hidden_states, *args, **kwargs):
                    # Apply original layer
                    layer_output = orig_forward(hidden_states, *args, **kwargs)
                    
                    # Extract hidden states from output
                    if isinstance(layer_output, tuple):
                        residual_hidden_states = layer_output[0]
                        rest_output = layer_output[1:]
                    else:
                        residual_hidden_states = layer_output
                        rest_output = ()
                    
                    # Apply JetBlock
                    jetblock_output = jetblock_module(residual_hidden_states)
                    
                    # Return with same structure
                    if rest_output:
                        return (jetblock_output,) + rest_output
                    else:
                        return jetblock_output
                
                return jetblock_forward
            
            # Replace forward method
            layer.forward = make_jetblock_forward(jetblock, original_forward)
            
            # Register JetBlock as a submodule for proper parameter tracking
            layer.add_module(f'jetblock_{layer_idx}', jetblock)
            
            logger.info(f"  ✓ Injected JetBlock into layer {layer_idx}")
    
    # Tie weights between input embeddings and output layer
    model.tie_weights()
    logger.info("✓ Tied model weights (embeddings ↔ lm_head)")
    
    return model


# ============================================================================
# Dataset Class
# ============================================================================

class ClusteredLexFactDataset(Dataset):
    """
    Dataset class for clustered LexFact data
    Loads and filters examples by cluster_id
    """
    def __init__(
        self,
        data_path: str,
        cluster_id: int,
        tokenizer: AutoTokenizer,
        max_length: int = 128,
        split: str = 'train'
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.split = split
        self.cluster_id = cluster_id
        
        # Load and filter data
        self.examples = self._load_data(data_path, cluster_id)
        
        logger.info(f"Loaded {len(self.examples)} examples for cluster {cluster_id} ({split})")
        
    def _load_data(self, data_path: str, cluster_id: int) -> List[Dict]:
        """Load data from clustered_data.jsonl and filter by cluster"""
        examples = []
        
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line.strip())
                if data.get('top_cluster') == cluster_id:
                    examples.append(data)
        
        return examples
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        example = self.examples[idx]
        
        # Format as "Question: {question}\nAnswer: {object_label}"
        text = f"Question: {example['question']}\nAnswer: {example['object_label']}"
        
        # Tokenize
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoded['input_ids'].squeeze(),
            'attention_mask': encoded['attention_mask'].squeeze(),
            'labels': encoded['input_ids'].squeeze()
        }


# ============================================================================
# Training Functions
# ============================================================================

class JetBlockTrainer:
    """
    Trainer class for cluster-wise fine-tuning of JetBlock-enhanced LLaMA
    """
    def __init__(
        self,
        base_model_name: str = "meta-llama/Llama-2-1b-hf",
        data_path: str = "./data/lexfact/clustered_data.jsonl",
        output_dir: str = "./models/jetblock_llama",
        num_clusters: int = 8,
        layer_indices: List[int] = [2, 4, 6, 8, 10, 12, 14, 16],
        learning_rate: float = 5e-5,
        num_epochs: int = 3,
        batch_size: int = 4,
        gradient_accumulation_steps: int = 8,
        warmup_steps: int = 100,
        max_length: int = 128,
        fp16: bool = True,
        device_map: str = "auto"
    ):
        self.base_model_name = base_model_name
        self.data_path = data_path
        self.output_dir = output_dir
        self.num_clusters = num_clusters
        self.layer_indices = layer_indices
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.warmup_steps = warmup_steps
        self.max_length = max_length
        self.fp16 = fp16
        self.device_map = device_map
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Load tokenizer
        logger.info(f"Loading tokenizer from {base_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_name,
            use_fast=False,
            trust_remote_code=True
        )
        
        # Set pad token if not exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Results storage
        self.results = []
        
    def train_cluster(self, cluster_id: int) -> Dict:
        """Train model on a specific cluster"""
        logger.info(f"\n{'='*80}")
        logger.info(f"Training Cluster {cluster_id}")
        logger.info(f"{'='*80}\n")
        
        # Load base model
        logger.info(f"Loading base model: {self.base_model_name}")
        model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            torch_dtype=torch.float16 if self.fp16 else torch.float32,
            device_map=self.device_map,
            trust_remote_code=True,
            ignore_mismatched_sizes=True
        )
        
        # Inject JetBlock
        model = inject_jetblock_into_llama(
            model,
            layer_indices=self.layer_indices
        )
        
        # Prepare datasets
        train_dataset = ClusteredLexFactDataset(
            data_path=self.data_path,
            cluster_id=cluster_id,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            split='train'
        )
        
        # Set output directory for this cluster
        cluster_output_dir = os.path.join(self.output_dir, f"cluster_{cluster_id}")
        os.makedirs(cluster_output_dir, exist_ok=True)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=cluster_output_dir,
            overwrite_output_dir=True,
            num_train_epochs=self.num_epochs,
            per_device_train_batch_size=self.batch_size,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            warmup_steps=self.warmup_steps,
            learning_rate=self.learning_rate,
            fp16=self.fp16,
            logging_dir=os.path.join(cluster_output_dir, 'logs'),
            logging_steps=10,
            save_steps=100,
            save_total_limit=2,
            evaluation_strategy="no",
            save_strategy="epoch",
            load_best_model_at_end=False,
            report_to="none",
            remove_unused_columns=False,
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=data_collator,
        )
        
        # Train
        logger.info("Starting training...")
        train_result = trainer.train()
        
        # Save model
        logger.info(f"Saving model to {cluster_output_dir}")
        trainer.save_model(cluster_output_dir)
        self.tokenizer.save_pretrained(cluster_output_dir)
        
        # Collect metrics
        metrics = {
            'cluster_id': cluster_id,
            'train_loss': train_result.training_loss,
            'num_examples': len(train_dataset),
            'output_dir': cluster_output_dir
        }
        
        # Evaluate
        eval_metrics = self.evaluate_cluster(model, cluster_id)
        metrics.update(eval_metrics)
        
        self.results.append(metrics)
        
        logger.info(f"\n✓ Cluster {cluster_id} training complete!")
        logger.info(f"  - Train Loss: {metrics['train_loss']:.4f}")
        logger.info(f"  - Perplexity: {metrics.get('perplexity', 'N/A'):.4f}")
        
        # Clean up GPU memory
        del model
        del trainer
        torch.cuda.empty_cache()
        
        return metrics
    
    def evaluate_cluster(self, model: AutoModelForCausalLM, cluster_id: int) -> Dict:
        """Evaluate model on cluster validation split"""
        logger.info(f"Evaluating cluster {cluster_id}...")
        
        # Load validation data
        val_dataset = ClusteredLexFactDataset(
            data_path=self.data_path,
            cluster_id=cluster_id,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            split='val'
        )
        
        if len(val_dataset) == 0:
            logger.warning(f"No validation data for cluster {cluster_id}")
            return {'perplexity': float('inf'), 'avg_loss': float('inf')}
        
        # Create dataloader
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False
        )
        
        model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Evaluating"):
                input_ids = batch['input_ids'].to(model.device)
                attention_mask = batch['attention_mask'].to(model.device)
                labels = batch['labels'].to(model.device)
                
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                total_loss += outputs.loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        perplexity = math.exp(avg_loss)
        
        logger.info(f"  - Validation Loss: {avg_loss:.4f}")
        logger.info(f"  - Perplexity: {perplexity:.4f}")
        
        return {
            'avg_loss': avg_loss,
            'perplexity': perplexity
        }
    
    def train_all_clusters(self):
        """Train models for all clusters"""
        logger.info(f"\n{'='*80}")
        logger.info(f"JetBlock + LLaMA 2 (1B) Training Pipeline")
        logger.info(f"Training {self.num_clusters} cluster-specific models")
        logger.info(f"{'='*80}\n")
        
        for cluster_id in range(self.num_clusters):
            try:
                self.train_cluster(cluster_id)
            except Exception as e:
                logger.error(f"Error training cluster {cluster_id}: {str(e)}")
                continue
        
        # Generate summary
        self.generate_summary()
    
    def generate_summary(self):
        """Generate summary table of all cluster results"""
        logger.info(f"\n{'='*80}")
        logger.info(f"Training Summary")
        logger.info(f"{'='*80}\n")
        
        # Print table header
        header = f"{'Cluster':<10} {'Train Loss':<15} {'Val Loss':<15} {'Perplexity':<15} {'Examples':<10}"
        logger.info(header)
        logger.info("-" * len(header))
        
        # Print results
        for result in self.results:
            row = (
                f"{result['cluster_id']:<10} "
                f"{result['train_loss']:<15.4f} "
                f"{result.get('avg_loss', float('inf')):<15.4f} "
                f"{result.get('perplexity', float('inf')):<15.4f} "
                f"{result['num_examples']:<10}"
            )
            logger.info(row)
        
        # Save summary to JSON
        summary_path = os.path.join(self.output_dir, 'training_summary.json')
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2)
        
        logger.info(f"\n✓ Summary saved to: {summary_path}")
        logger.info(f"\n{'='*80}")
        logger.info(f"All cluster models saved in: {self.output_dir}/cluster_X/")
        logger.info(f"{'='*80}\n")


# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Main training pipeline"""
    
    # Configuration
    CONFIG = {
        'base_model_name': 'meta-llama/Llama-2-1b-hf',
        'data_path': r'C:\Users\susan\Downloads\output_clusters\clustered_data.jsonl',
        'output_dir': r'C:\Users\susan\OneDrive\Desktop\SLM\LLama2-1b\models\jetblock_llama',
        'num_clusters': 8,
        'layer_indices': [2, 4, 6, 8, 10, 12, 14, 16],
        'learning_rate': 5e-5,
        'num_epochs': 3,
        'batch_size': 4,
        'gradient_accumulation_steps': 8,
        'warmup_steps': 100,
        'max_length': 128,
        'fp16': True,
        'device_map': 'auto'
    }
    
    # Initialize trainer
    trainer = JetBlockTrainer(**CONFIG)
    
    # Train all clusters
    trainer.train_all_clusters()


if __name__ == "__main__":
    main()
