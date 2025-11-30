from transformers import pipeline
from PIL import Image
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from pathlib import Path

# Using Google Gemma-3 4B model from Hugging Face
pipe = pipeline("image-text-to-text", model="google/gemma-3-4b-it", use_fast=True)

# Google Embedding Model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key="GEMINI_API_KEY",
)

# Lists to store generated texts and images path in memory
image_list = list()
image_paths = list()


# Function to caption image (image-text-to-image)
def image_captioner(path: str) -> str:
    image = Image.open(path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": "Describe the attached image in a paragraph very precisely and accurately, carefully identifying the important peoples, landmarks, places, objects, events, and time in the image.",
                },
            ],
        },
    ]
    pipe(text=messages)
    caption = pipe(text=messages)[0]["generated_text"][-1]["content"]
    return caption


# Function to store text embeddings in Qdrant vector database along with metadata
def store_in_vector_db():
    vector_store = QdrantVectorStore.from_texts(
        documents=image_list,
        metadatas=image_paths,
        embedding=embeddings,
        url="http://localhost:6333",
        collection_name="image-search",
    )


def main():
    # Run loop till your total number of photos
    for i in range(1, 51):
        # Path to your photos
        img_path = f"D:\Photos\{i}.jpg"
        print(f"Image : {img_path}")
        caption = image_captioner(img_path)
        image_list.append(caption)
        image_paths.append(img_path)
        print(f"Caption : {caption}\n")
        # Logging generated text by model into a file for backup
        with open("caption.txt", "a", encoding="utf-8") as f:
            f.write(caption + "\n\n")

    store_in_vector_db()


main()
print("Indexing is done 👍")
