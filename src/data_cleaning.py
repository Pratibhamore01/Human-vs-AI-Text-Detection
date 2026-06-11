import numpy as np
import pandas as pd
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download required resources (run once)
nltk.download('stopwords')

def cleaning_y():
    y = pd.read_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\y.csv")
    y.drop("Unnamed: 0" , axis = 1 , inplace = True)
    y_df = pd.DataFrame(y)
    def clean_y(a):
        if a == "AI":
            return 0
        else:
            return 1
           
    y_df["author_type"] = y_df["author_type"].apply(clean_y)
    y_df.to_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\y_cleaned.csv")
    return "Y Data Cleaned"

    
def cleaning_x():
    x = pd.read_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\x.csv") 
    x.drop("Unnamed: 0" , axis = 1 , inplace = True)

    def clean_text(text):
        # 1. Lowercase
        text = text.lower()
        
        # 2. Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # 4. Tokenize
        words = text.split()
        
        # 5. Remove stopwords
        stop_words = set(stopwords.words('english'))
        words = [word for word in words if word not in stop_words]
        
        # 6. Stemming
        stemmer = PorterStemmer()
        words = [stemmer.stem(word) for word in words]
        
        # Join back to string
        cleaned_text = ' '.join(words)
        
        return cleaned_text

    x = x["content_text"].apply(clean_text)
    x.to_csv(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\Data\x_cleaned.csv")
    return "X Data Cleaned"

print(cleaning_x())
print(cleaning_y())