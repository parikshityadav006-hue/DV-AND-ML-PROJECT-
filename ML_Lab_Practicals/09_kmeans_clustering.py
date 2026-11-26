# Implementation of K-Means Clustering

from sklearn.datasets import load_iris
from sklearn.cluster import KMeans

data = load_iris()
X = data.data

model = KMeans(n_clusters=3, random_state=42, n_init=10)
model.fit(X)

print("Cluster Labels:")
print(model.labels_)

print("Cluster Centers:")
print(model.cluster_centers_)

print("Inertia:", model.inertia_)
