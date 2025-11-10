import nltk
from nltk import word_tokenize, sent_tokenize, WordNetLemmatizer
import re

# Download required resources (run once)
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')

# ----------------------------------------------
# Tokenization
# ----------------------------------------------
text = "The green leaves are falling."

# Word Tokenization
word_tokens = word_tokenize(text)
print(word_tokens)
print(len(word_tokens), "\n")

# Sentence Tokenization
sent_tokens = sent_tokenize(text)
print(sent_tokens)
print(len(sent_tokens))

# ----------------------------------------------
# Lemmatization
# ----------------------------------------------
lemma = WordNetLemmatizer()

lms = []
# ✅ Iterate over word tokens, not characters
for word in word_tokens:
    lms.append(lemma.lemmatize(word))

print("\n".join(lms))

# ----------------------------------------------
# Regular Expression
# ----------------------------------------------
text = "Sachin Tendulkar is a creackter. His remuneration is $500."

digit = re.findall(r'\d+', text)
print(digit)

match = re.match(r'^His', text)
print(match)

search = re.search(r'Tendulkar', text)
print(search)

substitute = re.sub(r"Sachin Tendulkar", "Abdul Kalam", text)
text1 = re.sub(r"creackter", "great scientist", substitute)
print(text1)