import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# 1. Create sample customer data (200 customers)
np.random.seed(42)
groups = [
    (25, 25, 78),   # young, low income, high spending
    (32, 85, 82),   # young, high income, high spending
    (42, 55, 50),   # middle age, mid income, mid spending
    (45, 88, 17),   # older, high income, low spending
    (50, 26, 20),   # older, low income, low spending
]
rows = []
for age, income, spend in groups:
    for _ in range(40):
        rows.append([
            int(np.clip(np.random.normal(age, 5), 18, 70)),
            int(np.clip(np.random.normal(income, 8), 10, 140)),
            int(np.clip(np.random.normal(spend, 8), 1, 100)),
        ])

df = pd.DataFrame(rows, columns=["Age", "Annual Income (k$)", "Spending Score (1-100)"])
df.insert(0, "CustomerID", range(1, len(df) + 1))
df.insert(1, "Gender", np.random.choice(["Male", "Female"], len(df)))

features = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
X = StandardScaler().fit_transform(df[features])

# 2. Find best number of clusters
inertia, sil = [], []
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X, km.labels_))

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(range(2, 11), inertia, "o-")
plt.title("Elbow Method")
plt.xlabel("k")
plt.ylabel("Inertia")
plt.subplot(1, 2, 2)
plt.plot(range(2, 11), sil, "o-")
plt.title("Silhouette Score")
plt.xlabel("k")
plt.tight_layout()
plt.show()

# 3. Final model
k = 5
df["Segment"] = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)

# 4. Segment profile
print(df.groupby("Segment")[features].mean().round(1))
print(df["Segment"].value_counts().sort_index())

# 5. Visualize segments
plt.figure(figsize=(7, 5))
plt.scatter(df["Annual Income (k$)"], df["Spending Score (1-100)"],
            c=df["Segment"], cmap="viridis", s=50)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score")
plt.title("Customer Segments")
plt.show()

pca = PCA(n_components=2).fit_transform(X)
plt.figure(figsize=(7, 5))
plt.scatter(pca[:, 0], pca[:, 1], c=df["Segment"], cmap="viridis", s=50)
plt.title("Segments (PCA view)")
plt.show()

df.to_csv("customers_segmented.csv", index=False)