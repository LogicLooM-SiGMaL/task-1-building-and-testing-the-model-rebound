# Please write your code for the best performing system here ...
import pandas as pd
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
nltk.download('stopwords')
nltk.download('wordnet')
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

df = pd.read_csv('TRAIN.csv')

#Removes Punctuations
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

df["title_clean"] = df["title"].apply(clean_text)
df['text_clean'] = df["text"].apply(clean_text)

data = {
    'recall_class': [],
    'company_name': [],
    'product': [],
    'problem': [],
    'problem_description': [],
}

def preprocess(text):
    text = text.lower()

    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    words = text.split()

    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

    return ' '.join(words)

def recall_class(text):
    match = re.search(r'Recall Class:\s*([^\s]+)', text)
    return match.group(1) if match else None

def company(text):
    match = re.search(r'Name:\s*([^\n]+)', text)
    return match.group(1).strip() if match else None

def product(text):
    match = re.search(r'Product:\s*([^\n]+)', text)
    return match.group(1).strip() if match else None

def problem(text):
    match = re.search(r'Problem:\s*([^\n]+)', text)
    return match.group(1).strip() if match else None

def description(text):
    match = re.search(r'Description:\s*([^\n]+)', text)
    return match.group(1).strip() if match else None