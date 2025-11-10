import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# Load your IRIS dataset
iris = pd.read_csv(r"C:\Users\gnoob\Downloads\Iris.csv")

# Separate features and labels
x = iris.iloc[:, :-1].values
y = iris.iloc[:, -1].values

# Agglomerative Clustering
hc = AgglomerativeClustering(n_clusters=3)
y_pred = hc.fit_predict(x)

# Scatter plot of clusters (first two features)
plt.figure(figsize=(8, 5))
plt.scatter(x[y_pred == 0, 0], x[y_pred == 0, 1], s=50, c='red', label='Cluster 1')
plt.scatter(x[y_pred == 1, 0], x[y_pred == 1, 1], s=50, c='green', label='Cluster 2')
plt.scatter(x[y_pred == 2, 0], x[y_pred == 2, 1], s=50, c='blue', label='Cluster 3')
plt.xlabel('SepalLengthCm')
plt.ylabel('SepalWidthCm')
plt.title('Agglomerative Clustering of IRIS Dataset')
plt.legend()
plt.show()

# Dendrogram
plt.figure(figsize=(10, 5))
dend = dendrogram(linkage(x, method='ward'))
plt.title('Dendrogram for IRIS Dataset')
plt.xlabel('Samples')
plt.ylabel('Euclidean Distance')
plt.show()