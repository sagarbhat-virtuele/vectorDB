import chromadb
from sentence_transformers import SentenceTransformer
import numpy as np

# Connect to Chroma
client = chromadb.PersistentClient(path="./chroma_data")
collection = client.get_collection("tech_knowledge")

# Model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Query
query = "fastapi"
query_embedding = model.encode([query])[0].flatten()  # make 1D

# Fetch stored docs and embeddings
all_docs = collection.get(include=["documents", "embeddings", "metadatas"])
documents = [doc for sublist in all_docs["documents"] for doc in sublist]
metadatas = [meta for sublist in all_docs["metadatas"] for meta in sublist]
embeddings = [np.array(e).flatten() for sublist in all_docs["embeddings"] for e in sublist]  # flatten

# Cosine similarity
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

cos_similarities = [cosine_similarity(query_embedding, emb) for emb in embeddings]

# Chroma distances
chroma_results = collection.query(query_texts=[query], n_results=len(documents), include=["distances"])
chroma_distances = [d for sublist in chroma_results["distances"] for d in sublist]

# Combine and sort
combined = list(zip(documents, metadatas, chroma_distances, cos_similarities))
top_results = sorted(combined, key=lambda x: float(x[3]), reverse=True)[:5]  # cast to float

# Print
print(f"\n🔍 Query: {query}\n")
for doc, meta, chroma_dist, cos_sim in top_results:
    print(f"📘 Document: {doc[:120]}...")
    print(f"🏷️ Metadata: {meta}")
    print(f"📏 Chroma Distance: {round(chroma_dist, 4)} | Cosine Similarity: {round(cos_sim, 4)}")
    print("-" * 80)
