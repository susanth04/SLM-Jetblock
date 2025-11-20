"""
Hierarchical Clustering Script for LexFact Dataset
Generates focused subsets for fine-tuning LLMs to reduce hallucinations.
Performs top-level clustering by jurisdiction and sub-clustering by act type.
"""

import json
import os
import pandas as pd
import numpy as np

# Disable TensorFlow to speed up loading
os.environ['USE_TF'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import torch
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Check for GPU availability
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {DEVICE}")
if DEVICE == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Available GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# Configuration
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
INPUT_FILE = r"c:\Users\susan\OneDrive\Desktop\SLM\LexFact\data\prompts.jsonl"
OUTPUT_DIR = r"c:\Users\susan\OneDrive\Desktop\SLM\Clustering-the-data"
MIN_EXAMPLES_FOR_SUBCLUSTERING = 5
TOTAL_MIN_EXAMPLES = 50
TOP_K_RANGE = range(3, 11)
SUB_K_RANGE = range(2, 5)
TRAIN_SPLIT = 0.8

# Test data (fallback if file missing)
TEST_DATA = [
    {"qid":"Q168025","predicate":"applies to jurisdiction","object":"Q30","object_label":"United States of America","subject_label":"Rehabilitation Act of 1973","subject_class":["Act of Congress in the United States"],"question":"To what jurisdiction the \"Rehabilitation Act of 1973\" applies?","is_legal_case":False},
    {"qid":"Q211897","predicate":"applies to jurisdiction","object":"Q30","object_label":"United States of America","subject_label":"Naval Act of 1938","subject_class":["Act of Congress in the United States"],"question":"To what jurisdiction the \"Naval Act of 1938\" applies?","is_legal_case":False},
    {"qid":"Q285716","predicate":"applies to jurisdiction","object":"Q145","object_label":"United Kingdom","subject_label":"Transport Act 1962","subject_class":["Public General Act of the Parliament of the United Kingdom"],"question":"To what jurisdiction the \"Transport Act 1962\" applies?","is_legal_case":False},
    {"qid":"Q486302","predicate":"applies to jurisdiction","object":"Q30","object_label":"United States of America","subject_label":"Immigration Act of 1903","subject_class":["Act of Congress in the United States"],"question":"To what jurisdiction the \"Immigration Act of 1903\" applies?","is_legal_case":False},
    {"qid":"Q522454","predicate":"applies to jurisdiction","object":"Q30","object_label":"United States of America","subject_label":"Logan Act","subject_class":["Act of Congress in the United States"],"question":"To what jurisdiction the \"Logan Act\" applies?","is_legal_case":False}
]


def load_data(file_path):
    """Load JSONL data into pandas DataFrame."""
    if not os.path.exists(file_path):
        print(f"⚠️  File not found: {file_path}")
        print("Using test data instead...")
        return pd.DataFrame(TEST_DATA)
    
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue
    
    df = pd.DataFrame(data)
    print(f"✓ Loaded {len(df)} examples from {file_path}")
    return df


def prepare_embeddings(df, model, text_col='combined_text'):
    """Generate embeddings for clustering."""
    print(f"Generating embeddings for {len(df)} examples...")
    embeddings = model.encode(df[text_col].tolist(), show_progress_bar=True)
    return embeddings


def find_optimal_k(embeddings, k_range):
    """Find optimal number of clusters using silhouette score."""
    if len(embeddings) < max(k_range):
        return min(len(embeddings) // 2, max(k_range))
    
    scores = []
    for k in k_range:
        if k >= len(embeddings):
            continue
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        score = silhouette_score(embeddings, labels)
        scores.append((k, score))
    
    if not scores:
        return 3
    
    optimal_k = max(scores, key=lambda x: x[1])[0]
    print(f"Optimal k: {optimal_k} (silhouette: {max(scores, key=lambda x: x[1])[1]:.3f})")
    return optimal_k


def perform_clustering(embeddings, k):
    """Perform KMeans clustering."""
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
    labels = kmeans.fit_predict(embeddings)
    return labels, kmeans


def analyze_clusters(df, cluster_col='top_cluster'):
    """Print cluster statistics."""
    print(f"\n{'='*60}")
    print(f"Cluster Analysis: {cluster_col}")
    print(f"{'='*60}")
    
    for cluster_id in sorted(df[cluster_col].unique()):
        cluster_df = df[df[cluster_col] == cluster_id]
        print(f"\n📊 Cluster {cluster_id} (n={len(cluster_df)})")
        
        # Dominant jurisdiction
        if 'object_label' in cluster_df.columns:
            top_jurisdictions = cluster_df['object_label'].value_counts().head(3)
            print(f"  Top jurisdictions: {dict(top_jurisdictions)}")
        
        # Dominant act types
        if 'subject_class' in cluster_df.columns:
            act_types = []
            for classes in cluster_df['subject_class'].dropna():
                if isinstance(classes, list):
                    act_types.extend(classes)
                elif isinstance(classes, str):
                    try:
                        act_types.extend(eval(classes))
                    except:
                        act_types.append(classes)
            if act_types:
                top_acts = Counter(act_types).most_common(3)
                print(f"  Top act types: {dict(top_acts)}")
        
        # Sample questions
        print(f"  Sample questions:")
        for q in cluster_df['question'].head(2):
            print(f"    - {q[:80]}...")


def perform_subclustering(df, model, cluster_col='top_cluster', sub_col='sub_cluster'):
    """Perform sub-clustering within each top-level cluster."""
    print(f"\n{'='*60}")
    print("Performing Sub-Clustering")
    print(f"{'='*60}")
    
    df[sub_col] = -1
    
    for cluster_id in sorted(df[cluster_col].unique()):
        cluster_df = df[df[cluster_col] == cluster_id]
        
        if len(cluster_df) < MIN_EXAMPLES_FOR_SUBCLUSTERING:
            print(f"Cluster {cluster_id}: Skipping (only {len(cluster_df)} examples)")
            df.loc[df[cluster_col] == cluster_id, sub_col] = 0
            continue
        
        print(f"\nCluster {cluster_id}: Sub-clustering {len(cluster_df)} examples...")
        
        # Re-embed on question alone
        sub_embeddings = model.encode(cluster_df['question'].tolist(), show_progress_bar=False)
        
        # Find optimal k for sub-clustering
        max_sub_k = min(max(SUB_K_RANGE), len(cluster_df) // 2)
        sub_k_range = range(min(SUB_K_RANGE), max_sub_k + 1)
        
        if len(sub_k_range) > 0 and len(cluster_df) >= min(SUB_K_RANGE):
            sub_k = find_optimal_k(sub_embeddings, sub_k_range)
            sub_labels, _ = perform_clustering(sub_embeddings, sub_k)
            df.loc[df[cluster_col] == cluster_id, sub_col] = sub_labels
            print(f"  Created {sub_k} sub-clusters")
        else:
            df.loc[df[cluster_col] == cluster_id, sub_col] = 0
            print(f"  Single sub-cluster (insufficient data)")
    
    return df


def create_train_val_splits(df, output_dir, cluster_col='top_cluster', sub_col='sub_cluster'):
    """Create train/val splits for each cluster and save as JSONL."""
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print("Creating Train/Val Splits")
    print(f"{'='*60}")
    
    for cluster_id in sorted(df[cluster_col].unique()):
        cluster_df = df[df[cluster_col] == cluster_id].copy()
        
        # Stratify by sub-cluster if available
        stratify_col = None
        if sub_col in cluster_df.columns and cluster_df[sub_col].nunique() > 1:
            stratify_col = cluster_df[sub_col]
        
        try:
            if len(cluster_df) >= 2:
                train_df, val_df = train_test_split(
                    cluster_df,
                    train_size=TRAIN_SPLIT,
                    random_state=RANDOM_SEED,
                    stratify=stratify_col
                )
            else:
                train_df, val_df = cluster_df, pd.DataFrame()
        except ValueError:
            # Fallback if stratification fails
            train_df, val_df = train_test_split(
                cluster_df,
                train_size=TRAIN_SPLIT,
                random_state=RANDOM_SEED
            )
        
        # Save train split
        train_file = os.path.join(output_dir, f"cluster_{cluster_id}_train.jsonl")
        with open(train_file, 'w', encoding='utf-8') as f:
            for _, row in train_df.iterrows():
                f.write(json.dumps(row.to_dict(), ensure_ascii=False) + '\n')
        
        # Save val split
        val_file = os.path.join(output_dir, f"cluster_{cluster_id}_val.jsonl")
        with open(val_file, 'w', encoding='utf-8') as f:
            for _, row in val_df.iterrows():
                f.write(json.dumps(row.to_dict(), ensure_ascii=False) + '\n')
        
        print(f"✓ Cluster {cluster_id}: {len(train_df)} train, {len(val_df)} val")


def save_clustered_data(df, output_dir):
    """Save full clustered dataset."""
    output_file = os.path.join(output_dir, "clustered_data.jsonl")
    with open(output_file, 'w', encoding='utf-8') as f:
        for _, row in df.iterrows():
            f.write(json.dumps(row.to_dict(), ensure_ascii=False) + '\n')
    print(f"\n✓ Saved full clustered dataset to {output_file}")


def visualize_clusters(embeddings, labels, title="Cluster Visualization"):
    """Create PCA 2D visualization of clusters."""
    print("\nGenerating visualization...")
    
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    coords = pca.fit_transform(embeddings)
    
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=labels, cmap='tab10', alpha=0.6, s=50)
    plt.colorbar(scatter, label='Cluster ID')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    
    output_file = os.path.join(OUTPUT_DIR, "cluster_visualization.png")
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved visualization to {output_file}")
    plt.show()


def get_cluster_examples(df, cluster_id, n=3):
    """Fetch few-shot examples from a specific cluster."""
    cluster_df = df[df['top_cluster'] == cluster_id]
    samples = cluster_df.sample(min(n, len(cluster_df)), random_state=RANDOM_SEED)
    
    examples = []
    for _, row in samples.iterrows():
        examples.append({
            'question': row['question'],
            'answer': row.get('object_label', 'N/A'),
            'subject': row.get('subject_label', 'N/A')
        })
    
    return examples


def inference_routing_demo(df, model, new_query):
    """Demonstrate inference routing: embed query → predict cluster."""
    print(f"\n{'='*60}")
    print("Inference Routing Demo")
    print(f"{'='*60}")
    print(f"Query: {new_query}")
    
    # For demo, use first cluster's jurisdiction as context
    sample_jurisdiction = df.iloc[0].get('object_label', 'United States')
    combined_query = f"{new_query} {sample_jurisdiction}"
    
    query_embedding = model.encode([combined_query])
    
    # Find nearest cluster (simplified: compute distance to cluster centroids)
    cluster_embeddings = []
    for cluster_id in sorted(df['top_cluster'].unique()):
        cluster_df = df[df['top_cluster'] == cluster_id]
        cluster_texts = (cluster_df['question'] + ' ' + cluster_df['object_label']).tolist()
        cluster_emb = model.encode(cluster_texts).mean(axis=0)
        cluster_embeddings.append(cluster_emb)
    
    cluster_embeddings = np.array(cluster_embeddings)
    distances = np.linalg.norm(cluster_embeddings - query_embedding, axis=1)
    predicted_cluster = np.argmin(distances)
    
    print(f"Predicted cluster: {predicted_cluster}")
    print(f"\nFew-shot examples from cluster {predicted_cluster}:")
    examples = get_cluster_examples(df, predicted_cluster, n=3)
    for i, ex in enumerate(examples, 1):
        print(f"  {i}. Q: {ex['question'][:70]}...")
        print(f"     A: {ex['answer']}")


def main():
    """Main execution pipeline."""
    print("="*60)
    print("LexFact Hierarchical Clustering Pipeline")
    print("="*60)
    
    # Load data
    df = load_data(INPUT_FILE)
    
    if len(df) == 0:
        print("❌ No data loaded. Exiting.")
        return
    
    # Handle missing fields
    df['question'] = df['question'].fillna('')
    df['object_label'] = df['object_label'].fillna('Unknown')
    df['subject_label'] = df['subject_label'].fillna('Unknown')
    
    # Create combined text for top-level clustering
    df['combined_text'] = df['question'] + ' ' + df['object_label']
    
    # Load embedding model
    print("\nLoading sentence-transformers model...")
    try:
        # Try with full model name first
        model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device=DEVICE, trust_remote_code=True)
    except Exception as e:
        print(f"⚠️  Could not load from HuggingFace: {e}")
        print("Trying alternative model name...")
        try:
            model = SentenceTransformer('all-MiniLM-L6-v2', device=DEVICE, trust_remote_code=True)
        except Exception as e2:
            print(f"⚠️  Could not load model: {e2}")
            print("Please run: huggingface-cli login")
            return
    print(f"Model loaded on: {DEVICE}")
    
    # Generate embeddings for top-level clustering
    top_embeddings = prepare_embeddings(df, model, 'combined_text')
    
    # Find optimal k and perform top-level clustering
    if len(df) >= TOTAL_MIN_EXAMPLES:
        optimal_k = find_optimal_k(top_embeddings, TOP_K_RANGE)
    else:
        optimal_k = min(3, len(df) // 2)
        print(f"⚠️  Small dataset ({len(df)} examples), using k={optimal_k}")
    
    top_labels, top_kmeans = perform_clustering(top_embeddings, optimal_k)
    df['top_cluster'] = top_labels
    
    # Analyze top-level clusters
    analyze_clusters(df, 'top_cluster')
    
    # Visualize top-level clusters
    visualize_clusters(top_embeddings, top_labels, "Top-Level Clusters (Jurisdiction)")
    
    # Perform sub-clustering
    if len(df) >= TOTAL_MIN_EXAMPLES:
        df = perform_subclustering(df, model)
        analyze_clusters(df, 'sub_cluster')
    else:
        print("\n⚠️  Skipping sub-clustering (insufficient examples)")
        df['sub_cluster'] = 0
    
    # Create train/val splits
    create_train_val_splits(df, OUTPUT_DIR)
    
    # Save full clustered dataset
    save_clustered_data(df, OUTPUT_DIR)
    
    # Demo: Get cluster examples
    print(f"\n{'='*60}")
    print("Demo: Get Cluster Examples")
    print(f"{'='*60}")
    for cluster_id in sorted(df['top_cluster'].unique())[:2]:
        print(f"\nCluster {cluster_id} examples:")
        examples = get_cluster_examples(df, cluster_id, n=3)
        for ex in examples:
            print(f"  - {ex['subject']}: {ex['question'][:60]}... → {ex['answer']}")
    
    # Demo: Inference routing
    test_query = "To what jurisdiction does the Privacy Act apply?"
    inference_routing_demo(df, model, test_query)
    
    print(f"\n{'='*60}")
    print("✅ Pipeline Complete!")
    print(f"{'='*60}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Total clusters: {df['top_cluster'].nunique()}")
    print(f"Total examples: {len(df)}")


if __name__ == "__main__":
    main()
