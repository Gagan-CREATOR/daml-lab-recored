import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from mpl_toolkits.mplot3d import Axes3D

# Load your IRIS dataset
iris = pd.read_csv(r"C:\Users\gnoob\Downloads\Iris.csv")

# Separate features and target
x = iris.iloc[:, :-1].values
y = iris.iloc[:, -1].values

# Split dataset (optional for clustering, not strictly needed)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# KMeans clustering
kmeans = KMeans(n_clusters=3, random_state=42)
y_pred = kmeans.fit_predict(x)

# 3D Visualization
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.scatter(x[y_pred == 0, 0], x[y_pred == 0, 1], x[y_pred == 0, 2], s=50, c='red', label='Cluster 1')
ax.scatter(x[y_pred == 1, 0], x[y_pred == 1, 1], x[y_pred == 1, 2], s=50, c='green', label='Cluster 2')
ax.scatter(x[y_pred == 2, 0], x[y_pred == 2, 1], x[y_pred == 2, 2], s=50, c='blue', label='Cluster 3')

# Plot centroids
ax.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], kmeans.cluster_centers_[:, 2], 
           s=150, c='yellow', label='Centroids', marker='X')

ax.set_xlabel('SepalLengthCm')
ax.set_ylabel('SepalWidthCm')
ax.set_zlabel('PetalLengthCm')
plt.legend()
plt.show()