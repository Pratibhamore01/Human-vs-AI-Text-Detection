import streamlit as st
import joblib
import string
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

st.set_page_config(page_title="AI vs Human Detector", page_icon="🤖", layout="centered")

# ------------------ MODERN UI STYLE ------------------

st.markdown("""
<style>

/* Main background */

.stApp {
background: linear-gradient(135deg,#141e30,#243b55);
color:white;
}

/* Title */

h1 {
text-align:center;
font-size:42px;
color:white;
}

/* Subtitle */

p {
text-align:center;
color:#d3d3d3;
}

/* Text Area */

textarea {
border-radius:12px !important;
border:2px solid #6c63ff !important;
background-color:#1f2a40 !important;
color:white !important;
font-size:16px !important;
}

/* Button */

.stButton>button {

background: linear-gradient(90deg,#6c63ff,#ff6584);
color:white;
font-size:18px;
font-weight:bold;
border:none;
border-radius:12px;
padding:12px 30px;
transition:0.3s;
}

/* Button Hover */

.stButton>button:hover {

transform:scale(1.05);
background: linear-gradient(90deg,#ff6584,#6c63ff);
}

/* Result Box */

.result-box {

padding:20px;
border-radius:12px;
text-align:center;
font-size:20px;
font-weight:bold;

}

</style>
""", unsafe_allow_html=True)

# ------------------ TITLE ------------------

st.title("🤖 AI vs Human Text Detector")

st.write(
"Detect whether a piece of text is **Human Written** or **AI Generated** using Machine Learning."
)

st.divider()

# ------------------ TEXT CLEANING ------------------

def clean_text(text):

    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))

    words = text.split()

    stop_words = set(stopwords.words('english'))
    words = [word for word in words if word not in stop_words]

    stemmer = PorterStemmer()
    words = [stemmer.stem(word) for word in words]

    return " ".join(words)

# ------------------ LOAD MODEL ------------------

model = joblib.load(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\models\modelv0.pkl")
preprocessor = joblib.load(r"C:\Users\Lenovo\OneDrive\Desktop\Human vs AI\models\preprocessorv0.pkl")

# ------------------ INPUT ------------------

user_text = st.text_area(
"✍ Enter your text",
height=200,
placeholder="Paste your text here..."
)

st.divider()

# ------------------ PREDICTION ------------------

if st.button("🔍 Detect Text"):

    if user_text.strip()=="":
        st.warning("Please enter some text")

    else:

        cleaned_text = clean_text(user_text)

        user_array = np.array(preprocessor.transform([cleaned_text]).todense())

        prediction = model.predict(user_array)

        probability = model.predict_proba(user_array)

        confidence = np.max(probability)*100

        st.subheader("Result")

        if prediction[0] == 1:

            st.markdown(f"""
            <div class="result-box" style="background:#00c853;">
            ✅ Human Written Text <br>
            Confidence: {confidence:.2f}%
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div class="result-box" style="background:#ff1744;">
            🤖 AI Generated Text <br>
            Confidence: {confidence:.2f}%
            </div>
            """, unsafe_allow_html=True)

        st.progress(int(confidence))

        st.balloons()

st.divider()

st.markdown(
"""
<center>

👨‍💻 **Project:** AI vs Human Text Detection  
Built using **Python | NLP | Machine Learning | Streamlit**

</center>
""",
unsafe_allow_html=True
)