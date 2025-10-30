import pandas as pd
import numpy as np
import faiss
import heapq
import time

# --- Lecture des CSV ---
# "adsSim_data_nodes.csv" contient les nœuds avec leur vecteur de caractéristiques
# "queries_structured.csv" contient les pubs avec vecteur A, vecteur Y et seuil D
noeuds = pd.read_csv("adsSim_data_nodes.csv")
pubs = pd.read_csv("queries_structured.csv")

# --- Préparer vecteurs des noeuds ---
# Extraire toutes les colonnes de features
feature_cols = [col for col in noeuds.columns if col.startswith('feature_')]
features_noeuds = noeuds[feature_cols].values.astype(np.float32)  # matrice N x F
node_ids = noeuds['node_id'].tolist()  # liste des IDs des nœuds
n_nodes = len(features_noeuds)         # nombre total de nœuds
n_features = features_noeuds.shape[1]  # dimension des vecteurs

# --- Préparer vecteurs des pubs ---
# Transformation des vecteurs sous forme de tableau numpy float32
def parse_vector(vec_str):
    return np.array([float(x) for x in vec_str.split(';')], dtype=np.float32)

pubs['A_array'] = pubs['A_vector'].apply(parse_vector)  # vecteur central de la pub
pubs['Y_array'] = pubs['Y_vector'].apply(parse_vector)  # vecteur de pondération des features

# --- Construire graphe k-NN classique (non pondéré) ---
# Chaque nœud est connecté à ses k voisins les plus proches selon distance euclidienne
k = 10
adjacency = {nid: [] for nid in node_ids}  # dictionnaire d’adjacence
distances, neighbors = np.zeros((n_nodes, k+1)), np.zeros((n_nodes, k+1), dtype=int)

for i in range(n_nodes):
    # calcul des distances euclidiennes à tous les autres nœuds
    dists = np.linalg.norm(features_noeuds[i] - features_noeuds, axis=1)
    idx = np.argsort(dists)[1:k+1]  # prendre les k plus proches, exclure soi-même
    for j in idx:
        adjacency[node_ids[i]].append((node_ids[j], dists[j]))  # ajouter voisin + distance

# --- Dijkstra pondéré par Y ---
# Calcul de la distance pondérée par le vecteur Y de la pub
def weighted_distance(a, b, y):
    return np.sqrt(np.sum(y * (a - b)**2))

# Exploration Dijkstra limitée aux nœuds voisins des seeds
def dijkstra_weighted(A, Y, D, seeds):
    visited = set()                     # nœuds déjà visités
    heap = [(0.0, seed) for seed in seeds]  # file de priorité (distance, node_id)
    nodes_hit = []                       # nœuds atteints avec dist <= D
    distances_hit = []                   # distances pondérées correspondantes

    while heap:
        dist_so_far, nid = heapq.heappop(heap)
        if nid in visited:
            continue
        visited.add(nid)

        node_feat = features_noeuds[node_ids.index(nid)]
        dist_weighted = weighted_distance(A, node_feat, Y)

        if dist_weighted <= D:
            nodes_hit.append(nid)
            distances_hit.append(dist_weighted)
            # Ajouter les voisins non visités à la heap
            for neighbor, _ in adjacency[nid]:
                if neighbor not in visited:
                    heapq.heappush(heap, (dist_weighted, neighbor))

    return nodes_hit, distances_hit

# --- FAISS pour pré-filtrage pondéré ---
# Cette étape limite les seeds pour Dijkstra aux k plus proches nœuds après pondération
pub_edges_summary = []  # résumé des correspondances pub -> nœud
edges = []              # liste détaillée des arêtes (pour export CSV)
start_time = time.time()

for _, pub in pubs.iterrows():
    pub_id, A, Y, D = pub['point_A'], pub['A_array'], pub['Y_array'], pub['D']
    
    # Préparer vecteurs pour FAISS : pondérer chaque dimension par sqrt(Y)
    A_scaled = A * np.sqrt(Y)
    nodes_scaled = features_noeuds * np.sqrt(Y)
    
    # Création d’un index FAISS sur les nœuds pondérés
    index = faiss.IndexFlatL2(n_features)
    index.add(nodes_scaled)
    
    # Recherche des k plus proches voisins ANN
    k_ann = min(50, n_nodes)
    _, indices = index.search(A_scaled.reshape(1, -1), k_ann)
    seeds = [node_ids[i] for i in indices[0]]  # nœuds initiaux pour Dijkstra

    # Exploration Dijkstra pondérée à partir des seeds
    nodes_hit, distances_hit = dijkstra_weighted(A, Y, D, seeds)
    
    # Stocker les résultats pour export CSV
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
print(f"✅ Matching pubs terminé en {end_time - start_time:.2f} s")

# --- Export CSV ---
edges_df = pd.DataFrame(edges, columns=['source', 'target', 'distance', 'type'])
edges_df.to_csv("graph_hybride.csv", index=False)

pub_summary_df = pd.DataFrame(pub_edges_summary)
pub_summary_df.to_csv("pubs_hybride.csv", index=False)
print("✅ Export terminé")
