import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('punkt')
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))
ps = PorterStemmer()
vector = TfidfVectorizer()

documents = ["apple boy cat", "apple cat dog", "dog egg fan"]

preprocessed = []
for doc in documents:
    # Tokenize
    tokens = word_tokenize(doc)

    # Stemming + stopword removal
    filtered = [ps.stem(word) for word in tokens if word.lower() not in stop_words]

    # Join back into a single string
    preprocessed.append(" ".join(filtered))

print("Preprocessed Documents:")
print(preprocessed)

word_score = vector.fit_transform(preprocessed)

print("\nTF-IDF Matrix (as array):")
print(word_score.toarray())

print("\nFeature Names (Vocabulary):")
print(vector.get_feature_names_out())