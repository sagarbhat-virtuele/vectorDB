# Similarity score ranges from 0 (exact match) to 2 (completely dissimilar)
import chromadb

# 1️⃣ Connect to the same persistent client
client = chromadb.PersistentClient(path="./chroma_data")

# 2️⃣ Get the same collection you created before
collection = client.get_collection("tech_knowledge")

# 3️⃣ Run a semantic query
query = "fastapi"

results = collection.query(
    query_texts=[query],   # text to search
    n_results=5             # number of similar results to return
)

# 4️⃣ Print results nicely
print(f"\n🔍 Query: {query}\n")
for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
    print(f"📘 Document: {doc[:120]}...")
    print(f"🏷️  Metadata: {meta}")
    print(f"📏 Similarity Score: {round(dist, 4)}")
    print("-" * 80)
