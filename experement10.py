from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Load dataset
iris = datasets.load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8)

# Initialize and train Random Forest
RF = RandomForestClassifier()
RF.fit(X_train, y_train)

# Predictions
y_pred = RF.predict(X_test)
y_pred_proba = RF.predict_proba(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="macro")
recall = recall_score(y_test, y_pred, average="macro")
f1 = f1_score(y_test, y_pred, average="macro")
auc = roc_auc_score(y_test, y_pred_proba, multi_class="ovr")

# Print metrics
print("ACCURACY : ", accuracy)
print("Precision : ", precision)
print("Recall : ", recall)
print("F1-SCORE : ", f1)
print("AUC : ", auc)