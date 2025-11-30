from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore

# Script to store caption in vector db from logged caption.txt file (in case main.py not run fully on slow systems)
image_list = list()
with open("caption.txt", "r", encoding="utf-8") as f:
    image_list = f.read().split("\n\n")

image_paths = [
    {"path": f"D:\\Photos\\{i+1}.jpg"} for i in range(41)
]

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key="GEMINI_API_KEY",
)

def store_in_vector_db():
    vector_store = QdrantVectorStore.from_texts(
        texts=image_list,
        metadatas=image_paths,
        embedding=embeddings,
        url="http://localhost:6333",
        collection_name="image-search",
    )

store_in_vector_db()
print("Indexing done 👍")
