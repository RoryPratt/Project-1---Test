from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, QuantileTransformer, PolynomialFeatures
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
from sklearn.metrics import PredictionErrorDisplay
import numpy as np

X, y = load_diabetes(return_X_y=True)


pipe = Pipeline([
    ("scale", PolynomialFeatures()),
    ("model", LinearRegression())
])

pipe.fit(X, y)

pred = pipe.predict(X)


print(r"R^2: {}", pipe.score(X, y))

plt.scatter(pred, y)

plt.show()
