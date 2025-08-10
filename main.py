#talk about multi variable regression 
# y = m1x1 +m2x2 +m3x3.......... + c
#implementation is the same as linear regression 

import numpy as np
import pandas as pd 
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

from sklearn.datasets import load_diabetes

diabetes = load_diabetes()

df = pd.DataFrame(diabetes.data, columns = diabetes.feature_names)
df["target"] = diabetes.target
print(df.head())

#using 2 variables to help evaluate this data set
#BMI - body mass index 
# bp - average blood pressure

X= df[["bmi","bp"]]
Y = df[["target"]]

#train split test 
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=5
)

#multivaraiable linear regression 
lin_model = LinearRegression()
lin_model.fit(X_train, Y_train)
y_pred_lin = lin_model.predict(X_test)
rmse_lin = np.sqrt(mean_squared_error(Y_test, y_pred_lin))
print(f"rmse(Linear Regression): {rmse_lin}")

#polynomial regresion (degree is 2)
poly = PolynomialFeatures(degree=2,include_bias= False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.fit_transform(X_test)

poly_model = LinearRegression()
poly_model.fit(X_train_poly,Y_train)
y_pred_poly = poly_model.predict(X_test_poly)
rmse_poly =np.sqrt(mean_squared_error(Y_test,y_pred_poly))
print(f"RMSE(Polynomial Regression,degree=2):{rmse_poly}")

#optional: see learned coeficients 
feat_names = ["bmi","bp"] + poly.get_feature_names_out(["bmi", "bp"]).tolist()[2:]
print("Linear Coeffs: ",dict(zip(["bmi,:bp"],lin_model.coef_)))
print("Poly features: ",poly.get_feature_names_out(["bmi","bp"]))
print("Poly Coeffs(first 5):",poly_model.coef_[:5])




