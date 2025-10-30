import pandas as pd
import numpy as np
import heapq
import time

# --- Lecture des CSV ---
noeuds = pd.read_csv("adsSim_data_nodes.csv")  # colonnes : node_id, feature_1..feature_N, clusterId
pubs = pd.read_csv("queries_structured.csv")   # colonnes : point_A, A_vector, Y_vector, D

# --- Extraire colonnes de features ---
feature_cols = [col for col in noeuds.columns if col.startswith('feature_')]
features_noeuds = noeuds[feature_cols].values.astype(np.float32)
node_ids = noeuds['node_id'].tolist()
n_nodes = len(features_noeuds)

print(f"Nombre de nœuds : {n_nodes}")

# --- Étape 1️⃣ : Construire le graphe k-NN pondéré ---
k = 10  # nombre de voisins
adjacency = {nid: [] for nid in node_ids}

for i in range(n_nodes):
    distances = np.linalg.norm(features_noeuds[i] - features_noeuds, axis=1)
    nearest_idx = np.argsort(distances)[1:k+1]  # ignorer self-loop
    for j in nearest_idx:
        adjacency[node_ids[i]].append((node_ids[j], distances[j]))

print("✅ Graphe k-NN construit")

# --- Étape 2️⃣ : Parsing vecteurs pubs ---
NUM_FEATURES = len(feature_cols)

def parse_vector(vec_str, length):
    parts = [float(x) for x in vec_str.split(';')]
    if len(parts) != length:
        raise ValueError(f"Vector length mismatch: {len(parts)} != {length}")
    return np.array(parts, dtype=np.float32)

pubs['A_array'] = pubs['A_vector'].apply(lambda x: parse_vector(x, NUM_FEATURES))
pubs['Y_array'] = pubs['Y_vector'].apply(lambda x: parse_vector(x, NUM_FEATURES))

# --- Étape 3️⃣ : Fonction distance pondérée ---
def weighted_distance(a, b, y):
    return np.sqrt(np.sum(y * (a - b) ** 2))

def find_nearest_node(A):
    distances = np.linalg.norm(features_noeuds - A, axis=1)
    idx = np.argmin(distances)
    return node_ids[idx]

# --- Étape 4️⃣ : Dijkstra pondéré pur ---
def dijkstra_weighted(pub_id, A, Y, D):
    start_node = find_nearest_node(A)
    visited = set()
    heap = [(0.0, start_node)]
    nodes_hit = []
    distances_hit = []

    while heap:
        cum_dist, node = heapq.heappop(heap)
        if node in visited:
            continue
        visited.add(node)

        node_feat = features_noeuds[node_ids.index(node)]
        dist_to_pub = weighted_distance(A, node_feat, Y)

        if dist_to_pub <= D:
            nodes_hit.append(node)
            distances_hit.append(dist_to_pub)
            # explorer les voisins
            for neighbor, edge_dist in adjacency[node]:
                if neighbor not in visited:
                    heapq.heappush(heap, (cum_dist + edge_dist, neighbor))

    return nodes_hit, distances_hit

# --- Étape 5️⃣ : Appliquer à toutes les pubs ---
pub_edges_summary = []
edges = []
start_time = time.time()

for _, pub in pubs.iterrows():
    pub_id, A, Y, D = pub['point_A'], pub['A_array'], pub['Y_array'], pub['D']
    nodes_hit, distances_hit = dijkstra_weighted(pub_id, A, Y, D)
    
    for nid, dist in zip(nodes_hit, distances_hit):
        edges.append((pub_id, nid, dist, 'pub-node'))
    
    pub_edges_summary.append({
        'pub_id': pub_id,
        'D': D,
        'num_nodes_hit': len(nodes_hit),
        'nodes_hit': ';'.join(map(str, nodes_hit)),
        'distances': ';'.join(f"{d:.6f}" for d in distances_hit)
    })

end_time = time.time()
print(f"⏱ Temps d’exécution total : {end_time - start_time:.2f} s")
print("✅ Matching des pubs terminé")

# --- Étape 6️⃣ : Export CSV ---
edges_df = pd.DataFrame(edges, columns=['source', 'target', 'distance', 'type'])
edges_df.to_csv("graph_djikstra.csv", index=False)

pub_summary_df = pd.DataFrame(pub_edges_summary)
pub_summary_df.to_csv("pubs_djikstra.csv", index=False)

print("✅ Fichiers exportés : 'graph_djikstra.csv' et 'pubs_djikstra.csv'")
