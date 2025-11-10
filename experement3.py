import nltk
from nltk.tokenize import word_tokenize
from nltk import pos_tag, ne_chunk
from nltk.tree import Tree

# --- Download required NLTK data ---
nltk.download('punkt')
nltk.download('maxent_ne_chunker')
nltk.download('maxent_ne_chunker_tab')
nltk.download('words')
nltk.download('averaged_perceptron_tagger_eng')

# --- Input text ---
text_input = 'Barack Obama is a prime minister of USA in the year of 2015. PM Modi is the P M of INDIA.'

# --- Tokenization & NER using NLTK ---
tokens = word_tokenize(text_input)
ner = ne_chunk(pos_tag(tokens))

print("Output in Tree: Tokens represented as ROOT")
print(ner)

# --- Extract Named Entities ---
ent_list = []
for subtree in ner:
    if isinstance(subtree, Tree):
        entity = " ".join([token for token, pos in subtree.leaves()])
        ent_list.append(entity)

print('Named_Entity:')
print(ent_list)

# --- spaCy Code ---
import spacy
nlp = spacy.load('en_core_web_sm')
doc = nlp(text_input)

named_entity = [ent.text for ent in doc.ents]
print(named_entity)