import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer , TfidfVectorizer
import joblib

def fe():
    x = pd.read_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\x_cleaned.csv")
    x.drop("Unnamed: 0" ,axis = 1 , inplace = True)
    y = pd.read_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\y_cleaned.csv")
    y.drop("Unnamed: 0" ,axis = 1 , inplace = True)
    xtrain , xtest , ytrain , ytest = train_test_split(x , y , test_size = 0.25)
    cv = CountVectorizer(ngram_range = (1,2) , max_features=1000)
    cv.fit(xtrain["content_text"])
    joblib.dump(cv , r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\models\preprocessorv0.pkl")
    cv_xtrain_tr = pd.DataFrame(np.array(cv.transform(xtrain["content_text"]).todense()))
    cv_xtest_tr = pd.DataFrame(np.array(cv.transform(xtest["content_text"]).todense()))
    cv_xtrain_tr.to_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\cv_xtrain.csv")
    cv_xtest_tr.to_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\cv_xtest.csv")
    ytrain.to_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\ytrain.csv")
    ytest.to_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\ytest.csv")
    tf = TfidfVectorizer(ngram_range = (1,2) , max_features=1000)
    tf.fit(xtrain["content_text"])
    tf_xtrain_tr = pd.DataFrame(np.array(tf.transform(xtrain["content_text"]).todense()))
    tf_xtest_tr = pd.DataFrame(np.array(tf.transform(xtest["content_text"]).todense()))
    tf_xtrain_tr.to_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\tf_xtrain.csv")
    tf_xtest_tr.to_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\tf_xtest.csv")
    return "All Feature Engineering Done"

print(fe())