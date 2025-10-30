import pandas as pd
import numpy as np
import time


# --- Lecture des CSV ---
noeuds = pd.read_csv("adsSim_data_nodes.csv")  # colonnes : node_id, feature_1...feature_N, clusterId
pubs = pd.read_csv("queries_structured.csv")   # colonnes : point_A, A_vector, Y_vector, D

# --- Extraire toutes les colonnes de features ---
feature_cols = [col for col in noeuds.columns if col.startswith('feature_')]
features_noeuds = noeuds[feature_cols].values
n_nodes = len(features_noeuds)

# --- 1️⃣ Graphe complet entre nœuds (METHODE BRUTE FORCE) ---
edges = []
for i in range(n_nodes):
    for j in range(i + 1, n_nodes):
        dist = np.linalg.norm(features_noeuds[i] - features_noeuds[j])
        edges.append((noeuds.iloc[i]['node_id'], noeuds.iloc[j]['node_id'], dist, 'node-node'))

print(f"Nombre de nœuds : {n_nodes}")
print(f"Nombre total d'arêtes nœud↔nœud : {len(edges)}")

# --- 2️⃣ Préparer les vecteurs des pubs ---
NUM_FEATURES = len(feature_cols)

def parse_vector(vec_str, length, label):
    parts = [float(x) for x in vec_str.split(';')]
    if len(parts) != length:
        raise ValueError(f"{label} length {len(parts)} != {length}")
    return np.array(parts, dtype=float)

pubs['A_array'] = pubs['A_vector'].apply(lambda x: parse_vector(x, NUM_FEATURES, 'A_vector'))
pubs['Y_array'] = pubs['Y_vector'].apply(lambda x: parse_vector(x, NUM_FEATURES, 'Y_vector'))

# --- 3️⃣ Arêtes pub ↔ nœud selon distance pondérée et D + préparation du CSV pub ---
pub_edges_summary = []
start = time.time()
for _, pub in pubs.iterrows():
    A = pub['A_array']
    Y = pub['Y_array']
    D = pub['D']
    pub_id = pub['point_A']
    
    nodes_hit = []
    distances = []
    
    for idx_node, node_feat in enumerate(features_noeuds):
        dist = np.sqrt(np.sum(Y * (A - node_feat)**2))
        if dist <= D:
            nodes_hit.append(noeuds.iloc[idx_node]['node_id'])
            distances.append(dist)
            edges.append((pub_id, noeuds.iloc[idx_node]['node_id'], dist, 'pub-node'))
    
    pub_edges_summary.append({
        'pub_id': pub_id,
        'D': D,
        'num_nodes_hit': len(nodes_hit),
        'nodes_hit': ';'.join(map(str, nodes_hit)),
        'distances': ';'.join(f"{d:.6f}" for d in distances)
    })

end = time.time()
print(f"⏱ Temps d’exécution : {end - start:.2f} secondes")

# --- 4️⃣ Export CSV arêtes complet ---
edges_df = pd.DataFrame(edges, columns=['source', 'target', 'distance', 'type'])
edges_df.to_csv("graph_bruteforce.csv", index=False)

# --- 5️⃣ Export CSV résumé pubs ---
pub_summary_df = pd.DataFrame(pub_edges_summary)
pub_summary_df.to_csv("pubs_bruteforce.csv", index=False)

print("✅ Graphe complet avec pubs exporté sous 'graph_bruteforce.csv'")
print("✅ Résumé pubs exporté sous 'pubs_bruteforce.csv'")


print(f"Nombre total d'arêtes après ajout des pubs : {len(edges)}")


