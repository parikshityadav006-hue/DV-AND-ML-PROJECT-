# Implementation of Dimensionality Reduction using PCA

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

data = load_iris()
X = data.data

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_new = pca.fit_transform(X_scaled)

print("Original Shape:", X.shape)
print("Reduced Shape:", X_new.shape)
print("First 5 Rows:")
print(X_new[:5])
print("Explained Variance:", pca.explained_variance_ratio_)
