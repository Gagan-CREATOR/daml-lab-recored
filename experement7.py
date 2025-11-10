import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

iris = pd.read_csv(r"C:\Users\gnoob\Downloads\Iris.csv")

# Multiple Linear Regression
x = iris[['SepalLengthCm', 'SepalWidthCm']]
y = iris['PetalLengthCm']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)
mlr_model = LinearRegression().fit(x_train, y_train)
y_pred_mlr = mlr_model.predict(x_test)

print("Multiple Linear Regression Predictions:\n", y_pred_mlr)
print("MAE:", metrics.mean_absolute_error(y_test, y_pred_mlr))
print("MSE:", metrics.mean_squared_error(y_test, y_pred_mlr))
print("RMSE:", np.sqrt(metrics.mean_squared_error(y_test, y_pred_mlr)))

# Simple Linear Regression
x = iris[['SepalLengthCm']]
y = iris['PetalLengthCm']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)
slr_model = LinearRegression().fit(x_train, y_train)
y_pred_slr = slr_model.predict(x_test)

print("\nSimple Linear Regression Predictions:\n", y_pred_slr)
print("MAE:", metrics.mean_absolute_error(y_test, y_pred_slr))
print("MSE:", metrics.mean_squared_error(y_test, y_pred_slr))
print("RMSE:", np.sqrt(metrics.mean_squared_error(y_test, y_pred_slr)))