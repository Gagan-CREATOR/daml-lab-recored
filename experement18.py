# Implementation Phase: Final Output (corrected)
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# Sample documents
doc = [
    "CETM is located in Paralakhemundi",
    "Paralakhemundi is located in Odisha",
    "Odisha is a state"
]

# TF-IDF vectorization
tfidf = TfidfVectorizer()
X = tfidf.fit_transform(doc).toarray()  # convert sparse matrix to dense
words = tfidf.get_feature_names_out()

print("Words:", words)
print("Original shape = ", X.shape, "\n")
print(X)

# Centering the data
X_centered = X - X.mean(axis=0)
print("Centered X:\n", X_centered, "\n")

# Covariance matrix
cov = np.cov(X_centered, rowvar=False)
print("Covariance matrix:\n", cov, "\n")

# Eigenvalues and Eigenvectors
eig_vals, eig_vecs = np.linalg.eigh(cov)
# Sort eigenvectors by descending eigenvalues
idx = eig_vals.argsort()[::-1]
eig_vecs = eig_vecs[:, idx[:2]]  # take top 2 eigenvectors

# Project data onto principal components
X_pca = np.dot(X_centered, eig_vecs)
print("Reduced shape = ", X_pca.shape)
print("PCA result:\n", X_pca)