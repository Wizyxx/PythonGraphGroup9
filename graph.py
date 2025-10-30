import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

# --- Lecture des CSV ---
# ⚠️ adapte les chemins à tes vrais fichiers
noeuds = pd.read_csv("adsSim_data_nodes.csv")   # colonnes : node_id, x, y, clusterId
pubs = pd.read_csv("queries_structured.csv")     # colonnes : point_A, x, y, D

noeuds = noeuds.head(10)
pubs = pubs.head(10)

# --- Vérification rapide ---
# print("Aperçu des noeuds :")
# print(noeuds.head())
# print("\nAperçu des pubs :")
# print(pubs.head())

# # --- Extraction des features (2D) ---
print("Aperçu des noeuds :")
features_noeuds = noeuds[['feature_1', 'feature_2']].values
print(features_noeuds)
print("\nAperçu des pubs :")
pubs[['feature_1', 'feature_2']] = pubs['A_vector'].str.split(';', expand=True).iloc[:, :2].astype(float)
features_pubs = pubs['A_vector'].str.split(';', expand=True).iloc[:, :2].astype(float).values
print(features_pubs)

# --- Calcul de la similarité cosinus ---
sim = cosine_similarity(features_pubs, features_noeuds)
print("\nMatrice de similarité :")
print(pd.DataFrame(sim, index=pubs['point_A'], columns=noeuds['node_id']))

# --- Pondération par Y ---
#weighted_sim = sim * pubs['D'].values.reshape(-1, 1)
weighted_sim = sim * 1
# --- Trouver le meilleur match pour chaque Pub ---
best_matches = np.argmax(weighted_sim, axis=1)
matches = []
for i, pub in enumerate(pubs['point_A']):
    noeud_match = noeuds.iloc[best_matches[i]]
    matches.append({
        'point_A': pub,
        'BestNoeud': noeud_match['node_id'],
        'ClusterNoeud': noeud_match.get('clusterId', None),
        'Score': weighted_sim[i, best_matches[i]]
    })

# matches_df = pd.DataFrame(matches)
# print("\nRésultats du matching :")
# print(matches_df)

# # --- Sauvegarde du résultat ---
# matches_df.to_csv("matches_2d.csv", index=False)
# print("\n✅ Fichier 'matches_2d.csv' exporté.")

# # --- Visualisation 2D ---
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


plt.xlabel("Feature 1 (x)")
plt.ylabel("Feature 2 (y)")
plt.title("Matching Pubs ↔ Noeuds (2D)")
plt.legend()
plt.grid(True)
plt.show()
