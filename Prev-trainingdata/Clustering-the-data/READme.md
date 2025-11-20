Top-Level Clustering:
The script found the optimal number of top-level clusters (k) to be 8. This was determined by evaluating the silhouette score for different values of k within the range of 3 to 10 (TOP_K_RANGE).
It used the KMeans algorithm with n_clusters=8, random_state=42, and n_init=10.
The silhouette score for this top-level clustering was 0.104.
Sub-Clustering:
Sub-clustering was performed within each of the 8 top-level clusters, but only for clusters with at least 5 examples (MIN_EXAMPLES_FOR_SUBCLUSTERING).
The script found an optimal number of sub-clusters (k) for each relevant top-level cluster. The possible range for k in sub-clustering was 2 to 4 (SUB_K_RANGE), but it was also limited by the number of examples in each cluster (at most half the number of examples).
The KMeans algorithm was used again for sub-clustering with the determined k for each cluster, random_state=42, and n_init=10.
The silhouette scores for the sub-clusters varied depending on the cluster (e.g., Cluster 0 had a silhouette of 0.040 with 3 sub-clusters, Cluster 4 had a silhouette of 0.949 with 3 sub-clusters).
Clusters that did not meet the minimum example threshold for sub-clustering were assigned a single sub-cluster (sub_cluster 0).
In summary, the code used KMeans twice: first on a combined representation of question and jurisdiction to create 8 main clusters, and then on the question text alone within those main clusters (where applicable) to create more detailed sub-groups. The number of sub-clusters varied per main cluster based on the data distribution and the optimal k found within the SUB_K_RANGE.
============================================================
Performing Sub-Clustering
============================================================

Cluster 0: Sub-clustering 708 examples...
Optimal k: 3 (silhouette: 0.040)    
  Created 3 sub-clusters

Cluster 1: Sub-clustering 1726 examples...
Optimal k: 2 (silhouette: 0.057)
  Created 2 sub-clusters

Cluster 2: Sub-clustering 839 examples...
Optimal k: 2 (silhouette: 0.057)
  Created 2 sub-clusters

Cluster 3: Sub-clustering 2355 examples...
Optimal k: 2 (silhouette: 0.084)
  Created 2 sub-clusters

Cluster 4: Sub-clustering 334 examples...
Optimal k: 3 (silhouette: 0.949)
  Created 3 sub-clusters

Cluster 5: Sub-clustering 729 examples...
Optimal k: 4 (silhouette: 0.042)
  Created 4 sub-clusters

Cluster 6: Sub-clustering 1508 examples...
Optimal k: 2 (silhouette: 0.073)
  Created 2 sub-clusters

Cluster 7: Sub-clustering 721 examples...
Optimal k: 4 (silhouette: 0.025)
  Created 4 sub-clusters

============================================================
Cluster Analysis: sub_cluster
============================================================

📊 Cluster 0 (n=4053)
  Top jurisdictions: {'United States of America': np.int64(1808), 'English': np.int64(192), 'United Kingdom': np.int64(104)}
  Top act types: {'United States Supreme Court decision': 2176, 'Act of Congress in the United States': 1146, 'legal case': 966}
  Sample questions:
    - To what jurisdiction the "Agricultural Adjustment Administration" applies?...
    - To what jurisdiction the "Northern Ireland Act 1998" applies?...

📊 Cluster 1 (n=3889)
  Top jurisdictions: {'Parliament of the United Kingdom': np.int64(614), 'United Kingdom': np.int64(363), 'United States of America': np.int64(350)}
  Top act types: {'United States Supreme Court decision': 1896, 'Public General Act of the Parliament of the United Kingdom': 1210, 'legal case': 855}
  Sample questions:
    - To what jurisdiction the "National Aeronautics and Space Act" applies?...
    - To what jurisdiction the "Clean Diamond Trade Act" applies?...

📊 Cluster 2 (n=734)
  Top jurisdictions: {'English': np.int64(252), 'United Kingdom': np.int64(239), 'United States of America': np.int64(178)}
  Top act types: {'Public General Act of the Parliament of the United Kingdom': 476, 'Act of Congress in the United States': 188, 'Act of the Parliament of India': 53}
  Sample questions:
    - To what jurisdiction the "Rehabilitation Act of 1973" applies?...
    - To what jurisdiction the "Transport Act 1962" applies?...

📊 Cluster 3 (n=244)
  Top jurisdictions: {'United States of America': np.int64(129), 'English': np.int64(96), 'India': np.int64(17)}
  Top act types: {'Act of Congress in the United States': 131, 'Public General Act of the Parliament of the United Kingdom': 95, 'Act of the Parliament of India': 17}
  Sample questions:
    - To what jurisdiction the "Naval Act of 1938" applies?...
    - To what jurisdiction the "Immigration Act of 1903" applies?...

============================================================
Creating Train/Val Splits
============================================================
✓ Cluster 0: 566 train, 142 val
✓ Cluster 1: 1380 train, 346 val
✓ Cluster 2: 671 train, 168 val
✓ Cluster 3: 1884 train, 471 val
✓ Cluster 4: 267 train, 67 val
✓ Cluster 5: 583 train, 146 val
✓ Cluster 6: 1206 train, 302 val
✓ Cluster 7: 576 train, 145 val

✓ Saved full clustered dataset to /content/sample_data/OUTPUT/clustered_data.jsonl

============================================================
Demo: Get Cluster Examples
============================================================

Cluster 0 examples:
  - Occupiers' Liability Act 1957: To what jurisdiction the "Occupiers' Liability Act 1957" app... → United Kingdom
  - Limitation Act 1980: To what jurisdiction the "Limitation Act 1980" applies?... → United Kingdom
  - Statute Law (Repeals) Act 1974: To what jurisdiction the "Statute Law (Repeals) Act 1974" ap... → United Kingdom

Cluster 1 examples:
  - Hawaii v. Office of Hawaiian Affairs: Who wrote the majority opinion of the case "Hawaii v. Office... → Samuel Alito
  - Marquez v. Screen Actors Guild Inc.: Who wrote the majority opinion of the case "Marquez v. Scree... → Sandra Day O'Connor
  - Lawrence v. Texas: Who wrote the majority opinion of the case "Lawrence v. Texa... → Anthony Kennedy

============================================================
Inference Routing Demo
============================================================
Query: To what jurisdiction does the Privacy Act apply?
Predicted cluster: 7

Few-shot examples from cluster 7:
  1. Q: To what jurisdiction the "Comprehensive Anti-Apartheid Act" applies?...
     A: United States of America
  2. Q: To what jurisdiction the "Copyright Act of 1790" applies?...
     A: United States of America
  3. Q: To what jurisdiction the "Former Soviet Union Demilitarization Act of ...
     A: United States of America

============================================================
✅ Pipeline Complete!
============================================================
Output directory: /content/sample_data/OUTPUT
Total clusters: 8
Total examples: 8920