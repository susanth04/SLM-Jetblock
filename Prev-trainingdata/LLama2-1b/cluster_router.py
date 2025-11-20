"""
Cluster Router for Automatic Model Selection
============================================

This module implements a routing mechanism to automatically select
the best cluster model for a given legal question.

It uses a lightweight classifier trained on question embeddings to
predict which cluster a question belongs to, then routes to the
appropriate specialized model.

Usage:
    router = ClusterRouter(models_dir="./models/jetblock_llama")
    answer = router.route_and_answer("What jurisdiction does the Clean Air Act apply to?")
"""

import os
import json
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from typing import List, Dict, Tuple
import logging
from inference import JetBlockInference

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ClusterClassifier(nn.Module):
    """Lightweight classifier for cluster prediction"""
    
    def __init__(self, input_dim: int = 768, num_clusters: int = 8, hidden_dim: int = 256):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_clusters)
        )
    
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.classifier(embeddings)


class ClusterRouter:
    """
    Routes legal questions to appropriate cluster-specific models
    """
    
    def __init__(
        self,
        models_dir: str = r"C:\Users\susan\OneDrive\Desktop\SLM\LLama2-1b\models\jetblock_llama",
        encoder_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        num_clusters: int = 8,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.models_dir = models_dir
        self.num_clusters = num_clusters
        self.device = device
        
        # Load encoder for question embeddings
        logger.info(f"Loading encoder: {encoder_model}")
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_model)
        self.encoder = AutoModel.from_pretrained(encoder_model).to(device)
        self.encoder.eval()
        
        # Initialize cluster classifier
        self.classifier = ClusterClassifier(
            input_dim=self.encoder.config.hidden_size,
            num_clusters=num_clusters
        ).to(device)
        
        # Cache for loaded models
        self.model_cache = {}
        
        logger.info("✓ Router initialized")
    
    def encode_question(self, question: str) -> torch.Tensor:
        """Encode question to embedding vector"""
        inputs = self.tokenizer(
            question,
            return_tensors='pt',
            truncation=True,
            max_length=128,
            padding=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.encoder(**inputs)
            # Use CLS token or mean pooling
            embeddings = outputs.last_hidden_state[:, 0, :]  # CLS token
        
        return embeddings
    
    def predict_cluster(self, question: str) -> Tuple[int, torch.Tensor]:
        """
        Predict which cluster a question belongs to
        
        Returns:
            cluster_id: Predicted cluster ID
            probabilities: Probability distribution over clusters
        """
        embeddings = self.encode_question(question)
        
        with torch.no_grad():
            logits = self.classifier(embeddings)
            probabilities = torch.softmax(logits, dim=-1)
            cluster_id = torch.argmax(probabilities, dim=-1).item()
        
        return cluster_id, probabilities[0]
    
    def train_classifier(
        self,
        data_path: str = r"C:\Users\susan\Downloads\output_clusters\clustered_data.jsonl",
        num_epochs: int = 10,
        batch_size: int = 32,
        learning_rate: float = 1e-3
    ):
        """
        Train the cluster classifier on labeled data
        
        This should be called once to train the routing model
        """
        logger.info("Training cluster classifier...")
        
        # Load training data
        questions = []
        labels = []
        
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line.strip())
                questions.append(data['question'])
                labels.append(data['top_cluster'])
        
        logger.info(f"Loaded {len(questions)} training examples")
        
        # Create dataset
        from torch.utils.data import TensorDataset, DataLoader
        
        # Encode all questions
        all_embeddings = []
        for i in range(0, len(questions), batch_size):
            batch = questions[i:i+batch_size]
            batch_inputs = self.tokenizer(
                batch,
                return_tensors='pt',
                truncation=True,
                max_length=128,
                padding=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.encoder(**batch_inputs)
                embeddings = outputs.last_hidden_state[:, 0, :]
                all_embeddings.append(embeddings.cpu())
        
        embeddings_tensor = torch.cat(all_embeddings, dim=0)
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        
        dataset = TensorDataset(embeddings_tensor, labels_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Training setup
        optimizer = torch.optim.Adam(self.classifier.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        self.classifier.train()
        
        for epoch in range(num_epochs):
            total_loss = 0
            correct = 0
            total = 0
            
            for batch_embeddings, batch_labels in dataloader:
                batch_embeddings = batch_embeddings.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.classifier(batch_embeddings)
                loss = criterion(outputs, batch_labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                correct += (predicted == batch_labels).sum().item()
                total += batch_labels.size(0)
            
            accuracy = 100 * correct / total
            logger.info(f"Epoch {epoch+1}/{num_epochs} - Loss: {total_loss/len(dataloader):.4f}, Accuracy: {accuracy:.2f}%")
        
        # Save classifier
        classifier_path = os.path.join(self.models_dir, "cluster_classifier.pt")
        torch.save(self.classifier.state_dict(), classifier_path)
        logger.info(f"✓ Classifier saved to {classifier_path}")
        
        self.classifier.eval()
    
    def load_classifier(self, path: str = None):
        """Load pre-trained classifier"""
        if path is None:
            path = os.path.join(self.models_dir, "cluster_classifier.pt")
        
        if os.path.exists(path):
            self.classifier.load_state_dict(torch.load(path, map_location=self.device))
            self.classifier.eval()
            logger.info(f"✓ Loaded classifier from {path}")
        else:
            logger.warning(f"Classifier not found at {path}")
    
    def get_model(self, cluster_id: int) -> JetBlockInference:
        """Load and cache cluster model"""
        if cluster_id not in self.model_cache:
            model_path = os.path.join(self.models_dir, f"cluster_{cluster_id}")
            logger.info(f"Loading model for cluster {cluster_id}")
            self.model_cache[cluster_id] = JetBlockInference(model_path)
        
        return self.model_cache[cluster_id]
    
    def route_and_answer(
        self,
        question: str,
        top_k: int = 1,
        return_probabilities: bool = False
    ) -> Dict:
        """
        Route question to appropriate model and generate answer
        
        Args:
            question: Legal question
            top_k: Number of top clusters to try
            return_probabilities: Whether to return cluster probabilities
            
        Returns:
            Dictionary with answer and metadata
        """
        # Predict cluster
        cluster_id, probabilities = self.predict_cluster(question)
        
        # Get top-k clusters
        top_k_values, top_k_indices = torch.topk(probabilities, k=min(top_k, self.num_clusters))
        
        results = {
            'question': question,
            'primary_cluster': cluster_id,
            'answers': []
        }
        
        if return_probabilities:
            results['cluster_probabilities'] = probabilities.cpu().tolist()
        
        # Generate answers from top-k clusters
        for i, (idx, prob) in enumerate(zip(top_k_indices, top_k_values)):
            cluster = idx.item()
            confidence = prob.item()
            
            try:
                model = self.get_model(cluster)
                answer = model.generate_answer(question)
                
                results['answers'].append({
                    'cluster_id': cluster,
                    'confidence': confidence,
                    'answer': answer,
                    'rank': i + 1
                })
            except Exception as e:
                logger.error(f"Error generating answer from cluster {cluster}: {str(e)}")
        
        return results
    
    def interactive_mode(self):
        """Run interactive Q&A session"""
        logger.info("\n" + "="*80)
        logger.info("JetBlock-LLaMA Interactive Legal Q&A")
        logger.info("Type 'quit' to exit")
        logger.info("="*80 + "\n")
        
        while True:
            question = input("\nQuestion: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                logger.info("Goodbye!")
                break
            
            if not question:
                continue
            
            result = self.route_and_answer(question, return_probabilities=True)
            
            print(f"\n{'─'*80}")
            print(f"Primary Cluster: {result['primary_cluster']}")
            print(f"Confidence: {result['answers'][0]['confidence']:.2%}")
            print(f"\nAnswer: {result['answers'][0]['answer']}")
            print(f"{'─'*80}")


def main():
    """Main routing demo"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Cluster Router for JetBlock-LLaMA')
    parser.add_argument('--train', action='store_true', help='Train the classifier')
    parser.add_argument('--interactive', action='store_true', help='Run interactive mode')
    parser.add_argument('--question', type=str, help='Single question to route')
    
    args = parser.parse_args()
    
    router = ClusterRouter()
    
    if args.train:
        router.train_classifier()
    elif args.interactive:
        router.load_classifier()
        router.interactive_mode()
    elif args.question:
        router.load_classifier()
        result = router.route_and_answer(args.question, return_probabilities=True)
        print(json.dumps(result, indent=2))
    else:
        print("Use --train, --interactive, or --question")


if __name__ == "__main__":
    main()
