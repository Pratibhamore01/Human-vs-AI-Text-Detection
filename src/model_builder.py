import numpy as np
import pandas as pd
from xgboost import XGBClassifier
import joblib


def builder():
    cv_xtrain = pd.read_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\cv_xtrain.csv")
    ytrain = pd.read_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\ytrain.csv")
    cv_xtrain.drop("Unnamed: 0" , axis = 1 , inplace = True)
    ytrain.drop("Unnamed: 0" , axis = 1 , inplace = True)
    xg1 = XGBClassifier() 
    xg1.fit(cv_xtrain, ytrain)
    joblib.dump(xg1 ,r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\models\modelv0.pkl")
    return "Model Stored"

print(builder())