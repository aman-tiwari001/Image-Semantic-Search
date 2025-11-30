# Local Image Semantic Search CLI 🔎🖼️

This project is a fully local semantic image search system that lets you search your personal image collection using natural language. It uses the `Google Gemma` `image-to-text model` to generate captions for each image, embeds those captions using `Gemini Embedding Model`, and stores the resulting vector embeddings in `Qdrant vector db` for high-speed similarity search. With `LangChain` handling retrieval and query interpretation, you can type queries like “a boy standing near a beach during sunset” and instantly get matching images based on meaning or pure semantics, not filenames or tags or keywords. Everything runs on your machine locally, no cloud dependencies, no data upload, and full privacy.

## Highlights

- 🚀 Local inferencing **Google Gemma 3 4B IT** (`google/gemma-3-4b-it`) for captioning
- 🧠 Embeddings via **Gemini Embedding 001** (`models/gemini-embedding-001`)
- 📦 Vector storage in **Qdrant** (via Docker)
- 🔍 Natural-language based semantic search over your image library
- 🖥️ GPU-aware runtime (`gpu.py`) and resumable indexing (`db.py`)

## Tech Stack

- **Python** 3.10+
- **Hugging Face** Transformers
- **LangChain** (`langchain`, `langchain-google-genai`, `langchain-qdrant`)
- **Qdrant** (run locally via Docker)
- **Google Gemma 3 4B IT** captioning model (`google/gemma-3-4b-it`)
- **Google Gemini** embeddings (`models/gemini-embedding-001`)
- **CUDA / NVIDIA GPU** (optional but recommended for faster inference)
- **Pillow** for viewing results
- **Docker** to run Qdrant vector database

## Architecture

```mermaid
flowchart LR
	 A[Local Images] --> B[main.py: Gemma Captioner]
	 B --> C[caption.txt]
	 C --> D[db.py: LangChain + Gemini]
	 D --> E[(Qdrant: image-search)]
	 F[User Query] --> G[search.py: Retriever]
	 G --> E
	 E --> H[Open best match in OS img viewer]
```

### Flow Overview

1. **Captioning (`main.py`)** — Runs `pipeline("image-text-to-text", model="google/gemma-3-4b-it")` over your images. Saves captions to `caption.txt`.
2. **Indexing (`db.py`)** — Reads `caption.txt`, pairs captions with paths like `D:\Photos\<index>.jpg`, embeds with `GoogleGenerativeAIEmbeddings("models/gemini-embedding-001")`, and upserts into Qdrant via `QdrantVectorStore`.
3. **Search or Retrieval (`search.py`)** — Embeds your query, performs similarity search in Qdrant, and opens the top image using Pillow.
4. **GPU Check (`gpu.py`)** — Prints CUDA device name and memory to ensure GPU is available before heavy inference.

## Prerequisites ✅

- Docker Desktop
- Hugging Face account (accept the gated `google/gemma-3-4b-it` model)
- Google Gemini API key (`models/gemini-embedding-001` enabled)
- Python 3.10+, `pip`, `virtualenv`
- NVIDIA GPU + CUDA drivers (optional but recommended)
- Hugging Face CLI (`huggingface-cli`)

## Setup & Run

1. Collect all the images you want to use and place them in a single folder (example: `D:\Photos`).

2. Rename each image in that folder using simple numeric filenames in increasing order, starting from 1. The naming format should be: `1.jpg, 2.jpg, 3.jpg, 4.jpg, etc.`

3. Start Qdrant on a custom port

```powershell
docker run --name qdrant-image-search -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant:latest
```

4. Create & activate a python virtual env, install deps

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

5. Install NVIDIA CUDA drivers and verify

```powershell
python gpu.py
```

You should see your GPU name and memory stats.

6. Authenticate Hugging Face

- Accept the Gemma gated model terms on its model card.
- Generate access token from Hugging Face and paste it on terminal when asked.
- Login: `huggingface-cli login` (use a token with write access).

7. Configure Gemini credentials

- Create a Google AI Studio API key.
- Replace `GEMINI_API_KEY` with actual Gemini API Key in code before running `main.py`, `db.py` or `search.py`.

8. Caption your images

```powershell
python main.py
```

This fills `caption.txt` as images are processed.

9. Index captions into Qdrant manually (If `main.py` was interrupted)

```powershell
python db.py
```

This embeds captions and upserts them into the `image-search` collection.

9. Search with natural language

```powershell
python search.py
```

Type a phrase (e.g., "three boys enjoying on Goa beach"). The top match opens in your OS default image viewer.

## Tips 💡

- `caption.txt` uses blank lines as separators; avoid editing it while `main.py` runs.
- Keep image paths consistent; `db.py` expects `D:\Photos\{index}.jpg` by default.
- Ensure you have replaced `GEMINI_API_KEY` in all scripts with original API key before running.
- Store images on your SSD/disk; Qdrant holds vectors + lightweight metadata only.
- If you rename the Qdrant collection, change it in both `db.py` and `search.py`.
