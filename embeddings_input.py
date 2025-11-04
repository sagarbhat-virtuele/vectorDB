from sentence_transformers import SentenceTransformer

# Load a lightweight, fast model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Input sentence
text = input("Enter a sentence: ")

# Get embedding (a list of numbers)
embedding = model.encode(text)

# Show the embedding
print(f"\nEmbedding vector for: \"{text}\"\n")
print(embedding)

# Show its size (dimension)
print(f"\nEmbedding dimension: {len(embedding)}")
