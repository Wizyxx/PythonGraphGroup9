import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # nécessaire pour la 3D

# --- Lecture des CSV ---
noeuds = pd.read_csv("adsSim_data_nodes.csv")   # colonnes : node_id, feature_1, feature_2, feature_3, clusterId
pubs = pd.read_csv("queries_structured.csv")     # colonnes : point_A, A_vector, D

# --- Limiter pour tests rapides ---
noeuds = noeuds.head(5)
pubs = pubs.head(3)

# --- Extraction des features (3D) ---
features_noeuds = noeuds[['feature_1', 'feature_2', 'feature_3']].values
pubs[['feature_1', 'feature_2', 'feature_3']] = pubs['A_vector'].str.split(';', expand=True).iloc[:, :3].astype(float)
features_pubs = pubs[['feature_1', 'feature_2', 'feature_3']].values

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

# --- Visualisation 3D avec sphères ---
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')

# Noeuds
ax.scatter(noeuds['feature_1'], noeuds['feature_2'], noeuds['feature_3'], c='blue', s=100, label='Noeuds')
for _, row in noeuds.iterrows():
    ax.text(row['feature_1'], row['feature_2'], row['feature_3'], str(row['node_id']), color='blue')

# Pubs
ax.scatter(features_pubs[:,0], features_pubs[:,1], features_pubs[:,2], c='red', s=100, label='Pubs')
for i, row in pubs.iterrows():
    ax.text(row['feature_1'], row['feature_2'], row['feature_3'], str(row['point_A']), color='red')
    
    # Sphere de rayon D autour de la pub
    u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
    x = row['D'] * np.cos(u) * np.sin(v) + row['feature_1']
    y = row['D'] * np.sin(u) * np.sin(v) + row['feature_2']
    z = row['D'] * np.cos(v) + row['feature_3']
    ax.plot_surface(x, y, z, color='red', alpha=0.1)

# Arêtes
for e in edges:
    pub_feat = pubs[pubs['point_A']==e[0]][['feature_1','feature_2','feature_3']].values[0]
    noeud_feat = noeuds[noeuds['node_id']==e[1]][['feature_1','feature_2','feature_3']].values[0]
    ax.plot([pub_feat[0], noeud_feat[0]],
            [pub_feat[1], noeud_feat[1]],
            [pub_feat[2], noeud_feat[2]],
            'r--', alpha=0.6)

# --- Forcer un aspect égal pour avoir de vraies sphères ---
ax.set_box_aspect([1,1,1])  # x:y:z = 1:1:1

ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.set_zlabel("Feature 3")
ax.set_title("Graphe Pub ↔ Noeuds avec Pondération (3D)")
ax.legend()
plt.show()
