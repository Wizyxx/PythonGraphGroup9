import pandas as pd
import numpy as np
import faiss
import time

# --- Lecture des CSV ---
noeuds = pd.read_csv("adsSim_data_nodes.csv")
pubs = pd.read_csv("queries_structured.csv")

# --- Extraire toutes les colonnes de features ---
feature_cols = [col for col in noeuds.columns if col.startswith('feature_')]
features_noeuds = noeuds[feature_cols].values.astype(np.float32)
node_ids = noeuds['node_id'].tolist()
n_nodes = len(features_noeuds)

# --- 1️⃣ Création d'un graphe k-NN pour nœuds ---
k = 10  # nombre de voisins proches
adjacency = {nid: [] for nid in node_ids}

for i in range(n_nodes):
    distances = np.linalg.norm(features_noeuds[i] - features_noeuds, axis=1)
    nearest_idx = np.argsort(distances)[1:k+1]  # ignorer self-loop
    for j in nearest_idx:
        adjacency[node_ids[i]].append((node_ids[j], distances[j]))

print("✅ Graphe k-NN construit")

# --- 2️⃣ Préparer vecteurs pubs ---
NUM_FEATURES = len(feature_cols)
def parse_vector(vec_str, length):
    parts = [float(x) for x in vec_str.split(';')]
    return np.array(parts, dtype=np.float32)

pubs['A_array'] = pubs['A_vector'].apply(lambda x: parse_vector(x, NUM_FEATURES))
pubs['Y_array'] = pubs['Y_vector'].apply(lambda x: parse_vector(x, NUM_FEATURES))

# --- 3️⃣ Construire index ANN pour recherche rapide ---
index = faiss.IndexFlatL2(NUM_FEATURES)
index.add(features_noeuds)

# --- 4️⃣ Recherche pub ↔ nœuds avec ANN ---
pub_edges_summary = []
edges = []

start_time = time.time()
for _, pub in pubs.iterrows():
    A = pub['A_array'].astype(np.float32)
    Y = pub['Y_array'].astype(np.float32)
    D = pub['D']
    pub_id = pub['point_A']

    # ANN: rechercher 50 voisins les plus proches
    k_ann = 50
    distances, indices = index.search(A.reshape(1, -1), k_ann)
    distances = distances.flatten()
    indices = indices.flatten()

    nodes_hit = []
    hit_distances = []

    for idx_node, approx_dist in zip(indices, distances):
        # calcul distance pondérée exacte
        node_feat = features_noeuds[idx_node]
        weighted_dist = np.sqrt(np.sum(Y * (A - node_feat)**2))
        if weighted_dist <= D:
            nid = node_ids[idx_node]
            nodes_hit.append(nid)
            hit_distances.append(weighted_dist)
            edges.append((pub_id, nid, weighted_dist, 'pub-node'))

    pub_edges_summary.append({
        'pub_id': pub_id,
        'D': D,
        'num_nodes_hit': len(nodes_hit),
        'nodes_hit': ';'.join(map(str, nodes_hit)),
        'distances': ';'.join(f"{d:.6f}" for d in hit_distances)
    })

end_time = time.time()
print(f"✅ Recherche pubs terminée en {end_time - start_time:.2f} s")
# --- 5️⃣ Export CSV ---
edges_df = pd.DataFrame(edges, columns=['source', 'target', 'distance', 'type'])
edges_df.to_csv("graph_ann.csv", index=False)

pub_summary_df = pd.DataFrame(pub_edges_summary)
pub_summary_df.to_csv("pubs_ann.csv", index=False)
print("✅ Fichiers CSV générés : 'graph_ann.csv' et 'pubs_ann.csv'")

