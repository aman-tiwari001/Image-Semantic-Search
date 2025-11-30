from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from PIL import Image

# Script to search / query images from embeddings stored in Qdrant
# Google Embeddings Model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key="GEMINI_API_KEY",
)

# Vector DB
vector_store = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333", collection_name="image-search", embedding=embeddings
)

query = ""
while query not in ("end", "END", "End"):
    query = input("👉 Enter your search term : ")
    print("Searching...")
    # Perform similarity search on stored image caption embeddings
    results = vector_store.similarity_search(query)
    print("Here we go 🤘\n")
    # Open the top image from search result
    img = Image.open(results[0].metadata["path"])
    img.show(f"Image - {query}")
