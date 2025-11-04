# Similarity score ranges from -1 (exact match) to 1 (completely dissimilar)
from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer('all-MiniLM-L6-v2')


sentences = [
    "FastAPI is a modern web framework for building APIs.",
    "LangChain helps connect LLMs with external data.",
    "I enjoy cooking pasta.",
    "hello",
    ".",
    "",
    "dfsdfsdfsdfsdfsdfsd",
    "1234567890",
    "01010"
]

query = "I am learning how to build APIs with FastAPI."

query_emb = model.encode(query, convert_to_tensor=True)
sentence_embs = model.encode(sentences, convert_to_tensor=True)

# Compute cosine similarities
cosine_scores = util.cos_sim(query_emb, sentence_embs)

# Print results
for sentence, score in zip(sentences, cosine_scores[0]):
    print(f"{sentence} --> Similarity: {score.item():.4f}")
