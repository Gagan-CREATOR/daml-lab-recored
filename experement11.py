from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

iris = datasets.load_iris()
x = iris.data
y = iris.target

x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.8)

svc_cl = svm.SVC(probability=True)
svc_cl.fit(x_train, y_train)

y_pred = svc_cl.predict(x_test)
y_pred_proba = svc_cl.predict_proba(x_test)

Accuracy = accuracy_score(y_test, y_pred)
Precision = precision_score(y_test, y_pred, average='macro')
Recall = recall_score(y_test, y_pred, average='macro')
F1 = f1_score(y_test, y_pred, average='macro')
AUC = roc_auc_score(y_test, y_pred_proba, multi_class='ovr')

print("Accuracy : ", Accuracy)
print("Precision : ", Precision)
print("Recall : ", Recall)
print("F1_score : ", F1)
print("AUC : ", AUC)