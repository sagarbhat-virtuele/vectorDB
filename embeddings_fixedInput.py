from sentence_transformers import SentenceTransformer

# Load a lightweight, fast model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Input sentence
sentences = [
    "I love coding.",
    "I enjoy writing Python.",
    "The sky is blue."
]

embeddings = model.encode(sentences)

for sentence, emb in zip(sentences, embeddings):
    print(f"\nSentence: {sentence}")
    print(f"Embedding (first 5 dims): {emb[:5]}")