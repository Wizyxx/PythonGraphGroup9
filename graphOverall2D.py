import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Lecture des CSV ---
noeuds = pd.read_csv("adsSim_data_nodes.csv")   # colonnes : node_id, feature_1, feature_2, clusterId
pubs = pd.read_csv("queries_structured.csv")     # colonnes : point_A, A_vector, D

# --- Limiter pour tests rapides ---
noeuds = noeuds.head(5)
pubs = pubs.head(3)

# --- Extraction des features (2D) ---
features_noeuds = noeuds[['feature_1', 'feature_2']].values
pubs[['feature_1', 'feature_2']] = pubs['A_vector'].str.split(';', expand=True).iloc[:, :2].astype(float)
features_pubs = pubs[['feature_1', 'feature_2']].values

# --- Construire les arêtes pub ↔ noeuds selon D ---
edges = []
for i, pub in pubs.iterrows():
    pub_feat = features_pubs[i]
    D = pub['D']
    distances = np.linalg.norm(features_noeuds - pub_feat, axis=1)
    for j, dist in enumerate(distances):
        if dist <= D:
            edges.append((pub['point_A'], noeuds.iloc[j]['node_id'], dist))

print("Arêtes (pub → noeuds dans le rayon D) :")
for e in edges:
    print(e)

# --- Visualisation ---
plt.figure(figsize=(6,6))

# Noeuds
plt.scatter(noeuds['feature_1'], noeuds['feature_2'], c='blue', label='Noeuds', s=100)
for _, row in noeuds.iterrows():
    plt.text(row['feature_1'] + 0.3, row['feature_2'] + 0.3, str(row['node_id']), color='blue')

# Pubs
plt.scatter(features_pubs[:,0], features_pubs[:,1], c='red', label='Pubs', s=100)
for i, row in pubs.iterrows():
    plt.text(row['feature_1'] + 0.3, row['feature_2'] + 0.3, str(row['point_A']), color='red')
    # Cercle de rayon D
    circle = plt.Circle((row['feature_1'], row['feature_2']), row['D'], color='red', fill=False, linestyle='--', alpha=0.3)
    plt.gca().add_patch(circle)

# Arêtes
for e in edges:
    pub_feat = pubs[pubs['point_A']==e[0]][['feature_1','feature_2']].values[0]
    noeud_feat = noeuds[noeuds['node_id']==e[1]][['feature_1','feature_2']].values[0]
    plt.plot([pub_feat[0], noeud_feat[0]], [pub_feat[1], noeud_feat[1]], 'r--', alpha=0.6)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Graphe Pub ↔ Noeuds selon D")
plt.legend()
plt.grid(True)
plt.axis('equal')
plt.show()
