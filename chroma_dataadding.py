
import chromadb
from sentence_transformers import SentenceTransformer
import random

# 1️⃣ Initialize persistent Chroma client
client = chromadb.PersistentClient(path="./chroma_data")

# 2️⃣ Create or get a collection
collection = client.get_or_create_collection(name="tech_knowledge")

# 3️⃣ Load a large dummy dataset (simulate real text data)
topics = [
    "FastAPI", "Flask", "Python", "Machine Learning", "Deep Learning", "Docker",
    "Kubernetes", "AWS", "Databases", "SQL", "NoSQL", "Redis", "MongoDB",
    "Git", "DevOps", "NLP", "Transformers", "LLMs", "LangChain", "Vector Databases"
]

dataset = []
for topic in topics:
    for i in range(200):  # 200 samples per topic → total 4000 docs
        text = f"{topic} is an important concept in backend and AI systems. Example {i}. " \
               f"It is widely used for building scalable applications and efficient pipelines."
        dataset.append(text)

print(f"Total documents prepared: {len(dataset)}")

# 4️⃣ Create embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(dataset, show_progress_bar=True).tolist()

# 5️⃣ Generate unique IDs
ids = [f"doc_{i}" for i in range(len(dataset))]

# 6️⃣ Store data in Chroma
collection.add(
    ids=ids,
    documents=dataset,
    embeddings=embeddings,
    metadatas=[{"topic": random.choice(topics)} for _ in range(len(dataset))]
)

print("✅ Data successfully stored in ChromaDB!")
print(f"Collection name: {collection.name}")
print("Stored at: ./chroma_data/")
