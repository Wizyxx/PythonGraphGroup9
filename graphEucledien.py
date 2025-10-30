import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Lecture des CSV ---
noeuds = pd.read_csv("adsSim_data_nodes.csv")   # colonnes : node_id, feature_1, feature_2, clusterId
pubs = pd.read_csv("queries_structured.csv")     # colonnes : point_A, A_vector, D

noeuds = noeuds.head(10)
pubs = pubs.head(10)

# --- Extraction des features (2D) ---
features_noeuds = noeuds[['feature_1', 'feature_2']].values
pubs[['feature_1', 'feature_2']] = pubs['A_vector'].str.split(';', expand=True).iloc[:, :2].astype(float)
features_pubs = pubs[['feature_1', 'feature_2']].values

# --- Calcul de la distance euclidienne ---
# distance[i,j] = distance entre pub i et noeud j
distances = np.linalg.norm(features_pubs[:, np.newaxis] - features_noeuds[np.newaxis, :], axis=2)
print("\nMatrice des distances Euclidiennes :")
print(pd.DataFrame(distances, index=pubs['point_A'], columns=noeuds['node_id']))

# --- Trouver le meilleur match pour chaque pub (distance minimale) ---
best_matches = np.argmin(distances, axis=1)
matches = []
for i, pub in enumerate(pubs['point_A']):
    noeud_match = noeuds.iloc[best_matches[i]]
    matches.append({
        'point_A': pub,
        'BestNoeud': noeud_match['node_id'],
        'ClusterNoeud': noeud_match.get('clusterId', None),
        'Distance': distances[i, best_matches[i]]
    })

matches_df = pd.DataFrame(matches)
print("\nRésultats du matching Euclidien :")
print(matches_df)

# --- Visualisation 2D ---
plt.figure(figsize=(6, 6))

# Noeuds
plt.scatter(noeuds['feature_1'], noeuds['feature_2'], c='blue', label='Noeuds', s=100)
for _, row in noeuds.iterrows():
    plt.text(row['feature_1'] + 1, row['feature_2'] + 1, row['node_id'], color='blue')

# Pubs
plt.scatter(pubs['feature_1'], pubs['feature_2'], c='red', label='Pubs', s=100)
for _, row in pubs.iterrows():
    plt.text(row['feature_1'] + 1, row['feature_2'] + 1, row['point_A'], color='red')

# Lignes de matching
for i, pub_id in enumerate(pubs['point_A']):
    matched_noeud = noeuds.iloc[best_matches[i]]
    plt.plot(
        [pubs.iloc[i]['feature_1'], matched_noeud['feature_1']],
        [pubs.iloc[i]['feature_2'], matched_noeud['feature_2']],
        'k--', alpha=0.6
    )

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Matching Pubs ↔ Noeuds (Euclidien 2D)")
plt.legend()
plt.grid(True)
plt.show()
