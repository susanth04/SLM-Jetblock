"""
Inference Script for JetBlock-Enhanced LLaMA Models
===================================================

This script provides inference capabilities for the cluster-specific models.
You can load a trained model and generate answers to legal questions.

Usage:
    python inference.py --cluster 0 --question "To what jurisdiction does the Clean Air Act apply?"
"""

import os
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class JetBlockInference:
    """Inference wrapper for JetBlock-enhanced LLaMA models"""
    
    def __init__(self, model_path: str, device: str = 'auto'):
        """
        Initialize inference engine
        
        Args:
            model_path: Path to trained model checkpoint
            device: Device to load model on ('auto', 'cuda', 'cpu')
        """
        logger.info(f"Loading model from {model_path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            use_fast=False,
            trust_remote_code=True
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map=device,
            trust_remote_code=True,
            ignore_mismatched_sizes=True
        )
        
        self.model.eval()
        logger.info("Model loaded successfully!")
    
    def generate_answer(
        self,
        question: str,
        max_new_tokens: int = 50,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True
    ) -> str:
        """
        Generate answer for a legal question
        
        Args:
            question: Legal question to answer
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            do_sample: Whether to use sampling
            
        Returns:
            Generated answer text
        """
        # Format prompt
        prompt = f"Question: {question}\nAnswer:"
        
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors='pt',
            truncation=True,
            max_length=128
        ).to(self.model.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract answer (text after "Answer:")
        if "Answer:" in generated_text:
            answer = generated_text.split("Answer:")[-1].strip()
        else:
            answer = generated_text
        
        return answer
    
    def batch_inference(self, questions: list, batch_size: int = 4) -> list:
        """
        Run inference on multiple questions
        
        Args:
            questions: List of questions
            batch_size: Batch size for processing
            
        Returns:
            List of answers
        """
        answers = []
        
        for i in range(0, len(questions), batch_size):
            batch = questions[i:i+batch_size]
            
            # Format prompts
            prompts = [f"Question: {q}\nAnswer:" for q in batch]
            
            # Tokenize batch
            inputs = self.tokenizer(
                prompts,
                return_tensors='pt',
                truncation=True,
                max_length=128,
                padding=True
            ).to(self.model.device)
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=50,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode
            for output in outputs:
                text = self.tokenizer.decode(output, skip_special_tokens=True)
                if "Answer:" in text:
                    answer = text.split("Answer:")[-1].strip()
                else:
                    answer = text
                answers.append(answer)
        
        return answers


def main():
    parser = argparse.ArgumentParser(description='JetBlock LLaMA Inference')
    parser.add_argument('--cluster', type=int, required=True, help='Cluster ID (0-7)')
    parser.add_argument('--question', type=str, required=True, help='Legal question to answer')
    parser.add_argument('--model_dir', type=str, 
                       default=r'C:\Users\susan\OneDrive\Desktop\SLM\LLama2-1b\models\jetblock_llama',
                       help='Base directory containing cluster models')
    parser.add_argument('--max_tokens', type=int, default=50, help='Max tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.7, help='Sampling temperature')
    parser.add_argument('--device', type=str, default='auto', help='Device (auto/cuda/cpu)')
    
    args = parser.parse_args()
    
    # Build model path
    model_path = os.path.join(args.model_dir, f'cluster_{args.cluster}')
    
    if not os.path.exists(model_path):
        logger.error(f"Model not found at {model_path}")
        logger.info("Please train the model first using jetblock_llama_trainer.py")
        return
    
    # Initialize inference
    inferencer = JetBlockInference(model_path, device=args.device)
    
    # Generate answer
    logger.info(f"\nQuestion: {args.question}")
    answer = inferencer.generate_answer(
        args.question,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature
    )
    logger.info(f"Answer: {answer}\n")


if __name__ == "__main__":
    main()
