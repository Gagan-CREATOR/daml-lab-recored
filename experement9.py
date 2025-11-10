from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

# Initialize Decision Tree Classifier
DT = DecisionTreeClassifier(random_state=42)

# Train the model
DT.fit(X_train, y_train)

# Make predictions
y_pred = DT.predict(X_test)
print("Predicted Labels:\n", y_pred)

# Calculate performance metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')

# For multi-class ROC AUC, use predicted probabilities
y_pred_proba = DT.predict_proba(X_test)
auc = roc_auc_score(y_test, y_pred_proba, multi_class="ovr")

# Print metrics
print("\nAccuracy :", accuracy)
print("Precision :", precision)
print("Recall :", recall)
print("F1-Score :", f1)
print("AUC :", auc)