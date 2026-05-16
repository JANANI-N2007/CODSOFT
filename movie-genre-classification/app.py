from flask import Flask, render_template, request
import pickle
import nltk
from nltk.corpus import stopwords
import re
import string

app = Flask(__name__)

# Load the trained model and vectorizer
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

def predict_genre(description):
    cleaned_desc = clean_text(description)
    vectorized_desc = vectorizer.transform([cleaned_desc])
    prediction = model.predict(vectorized_desc)
    return prediction[0]

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        plot = request.form.get('plot')
        if plot:
            genre = predict_genre(plot)
            return render_template('result.html', plot=plot, genre=genre)
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
