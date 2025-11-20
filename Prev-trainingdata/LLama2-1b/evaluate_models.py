"""
Evaluation and Analysis Script for JetBlock-LLaMA Models
========================================================

This script evaluates all cluster models and generates comprehensive reports:
- Per-cluster performance metrics
- Cross-cluster comparison
- Error analysis
- Visualization of results

Usage:
    python evaluate_models.py
"""

import os
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
import logging
from tqdm import tqdm
import math

# Add parent directory to path to import from main trainer
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from jetblock_llama_trainer import ClusteredLexFactDataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive evaluator for cluster-specific models"""
    
    def __init__(
        self,
        models_dir: str = r"C:\Users\susan\OneDrive\Desktop\SLM\LLama2-1b\models\jetblock_llama",
        data_path: str = r"C:\Users\susan\Downloads\output_clusters\clustered_data.jsonl",
        num_clusters: int = 8,
        max_length: int = 128,
        batch_size: int = 4
    ):
        self.models_dir = models_dir
        self.data_path = data_path
        self.num_clusters = num_clusters
        self.max_length = max_length
        self.batch_size = batch_size
        self.results = []
        
    def evaluate_cluster(self, cluster_id: int) -> Dict:
        """Evaluate a single cluster model"""
        logger.info(f"\nEvaluating Cluster {cluster_id}...")
        
        model_path = os.path.join(self.models_dir, f"cluster_{cluster_id}")
        
        if not os.path.exists(model_path):
            logger.warning(f"Model not found at {model_path}")
            return None
        
        # Load model and tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            use_fast=False,
            trust_remote_code=True
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            ignore_mismatched_sizes=True
        )
        
        model.eval()
        
        # Load validation dataset
        val_dataset = ClusteredLexFactDataset(
            data_path=self.data_path,
            cluster_id=cluster_id,
            tokenizer=tokenizer,
            max_length=self.max_length,
            split='val'
        )
        
        if len(val_dataset) == 0:
            logger.warning(f"No validation data for cluster {cluster_id}")
            return None
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False
        )
        
        # Evaluate
        total_loss = 0
        num_batches = 0
        all_losses = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Cluster {cluster_id}"):
                input_ids = batch['input_ids'].to(model.device)
                attention_mask = batch['attention_mask'].to(model.device)
                labels = batch['labels'].to(model.device)
                
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss.item()
                total_loss += loss
                all_losses.append(loss)
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        perplexity = math.exp(avg_loss)
        
        # Calculate statistics
        metrics = {
            'cluster_id': cluster_id,
            'avg_loss': avg_loss,
            'perplexity': perplexity,
            'min_loss': min(all_losses),
            'max_loss': max(all_losses),
            'std_loss': torch.std(torch.tensor(all_losses)).item(),
            'num_examples': len(val_dataset),
            'num_batches': num_batches
        }
        
        logger.info(f"  Loss: {avg_loss:.4f}, Perplexity: {perplexity:.4f}")
        
        # Clean up
        del model
        torch.cuda.empty_cache()
        
        return metrics
    
    def evaluate_all_clusters(self):
        """Evaluate all cluster models"""
        logger.info("="*80)
        logger.info("Evaluating All Cluster Models")
        logger.info("="*80)
        
        for cluster_id in range(self.num_clusters):
            try:
                metrics = self.evaluate_cluster(cluster_id)
                if metrics:
                    self.results.append(metrics)
            except Exception as e:
                logger.error(f"Error evaluating cluster {cluster_id}: {str(e)}")
                continue
        
        # Save results
        self.save_results()
        
        # Generate visualizations
        self.visualize_results()
        
        # Print summary
        self.print_summary()
    
    def save_results(self):
        """Save evaluation results to JSON"""
        output_path = os.path.join(self.models_dir, "evaluation_results.json")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2)
        logger.info(f"\n✓ Results saved to: {output_path}")
    
    def print_summary(self):
        """Print summary table"""
        logger.info("\n" + "="*80)
        logger.info("Evaluation Summary")
        logger.info("="*80 + "\n")
        
        header = f"{'Cluster':<10} {'Loss':<12} {'Perplexity':<12} {'Std Loss':<12} {'Examples':<10}"
        logger.info(header)
        logger.info("-" * len(header))
        
        for result in sorted(self.results, key=lambda x: x['cluster_id']):
            row = (
                f"{result['cluster_id']:<10} "
                f"{result['avg_loss']:<12.4f} "
                f"{result['perplexity']:<12.2f} "
                f"{result['std_loss']:<12.4f} "
                f"{result['num_examples']:<10}"
            )
            logger.info(row)
        
        # Overall statistics
        avg_perplexity = sum(r['perplexity'] for r in self.results) / len(self.results)
        logger.info("\n" + "-" * len(header))
        logger.info(f"Average Perplexity across all clusters: {avg_perplexity:.2f}")
        logger.info("="*80 + "\n")
    
    def visualize_results(self):
        """Generate visualization plots"""
        if not self.results:
            logger.warning("No results to visualize")
            return
        
        # Set style
        sns.set_style("whitegrid")
        
        # Extract data
        clusters = [r['cluster_id'] for r in self.results]
        losses = [r['avg_loss'] for r in self.results]
        perplexities = [r['perplexity'] for r in self.results]
        num_examples = [r['num_examples'] for r in self.results]
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('JetBlock-LLaMA Cluster Model Evaluation', fontsize=16, fontweight='bold')
        
        # Plot 1: Average Loss per Cluster
        axes[0, 0].bar(clusters, losses, color='steelblue', alpha=0.7)
        axes[0, 0].set_xlabel('Cluster ID')
        axes[0, 0].set_ylabel('Average Loss')
        axes[0, 0].set_title('Validation Loss per Cluster')
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # Plot 2: Perplexity per Cluster
        axes[0, 1].bar(clusters, perplexities, color='coral', alpha=0.7)
        axes[0, 1].set_xlabel('Cluster ID')
        axes[0, 1].set_ylabel('Perplexity')
        axes[0, 1].set_title('Perplexity per Cluster')
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # Plot 3: Number of Examples per Cluster
        axes[1, 0].bar(clusters, num_examples, color='mediumseagreen', alpha=0.7)
        axes[1, 0].set_xlabel('Cluster ID')
        axes[1, 0].set_ylabel('Number of Examples')
        axes[1, 0].set_title('Dataset Size per Cluster')
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # Plot 4: Loss vs Dataset Size
        axes[1, 1].scatter(num_examples, losses, s=100, c=clusters, cmap='viridis', alpha=0.7)
        axes[1, 1].set_xlabel('Number of Examples')
        axes[1, 1].set_ylabel('Average Loss')
        axes[1, 1].set_title('Loss vs Dataset Size')
        axes[1, 1].grid(alpha=0.3)
        
        # Add colorbar for cluster ID
        sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=min(clusters), vmax=max(clusters)))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=axes[1, 1])
        cbar.set_label('Cluster ID')
        
        plt.tight_layout()
        
        # Save figure
        output_path = os.path.join(self.models_dir, "evaluation_plots.png")
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"✓ Plots saved to: {output_path}")
        
        plt.close()


def main():
    """Main evaluation pipeline"""
    evaluator = ModelEvaluator()
    evaluator.evaluate_all_clusters()


if __name__ == "__main__":
    main()
