# common.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

def load_data(path="datasets/phishing_site_urls.csv"):
    data = pd.read_csv(path)
    X = data['URL']
    y = data['Label'].map({'good':0, 'bad':1})
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test

def vectorize(X_train, X_test, max_features=5000):
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3,5), max_features=max_features)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    return X_train_vec, X_test_vec, vectorizer
