import numpy as np
import pandas as pd

def data_loader():
    data = pd.read_csv("C:\\Users\\Lenovo\\OneDrive\\Desktop\\Human vs AI\\AuthentiText_X_2026_AI_vs_Human_Detection_1K.csv")
    data = data[["content_text" , "author_type"]]
    x = data["content_text"]
    y =  data["author_type"]
    x.to_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\x.csv")
    y.to_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\y.csv")
    return "Data Loaded Successfully"


print(data_loader())