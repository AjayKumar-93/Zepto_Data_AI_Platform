import os
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# =====================================================
# CONFIGURATION
# =====================================================

DOCS_FOLDER = "docs"

DB_FOLDER = "chroma_db"

COLLECTION_NAME = "zepto_policies"

MODEL_NAME = "all-MiniLM-L6-v2"

# =====================================================
# LOAD EMBEDDING MODEL
# =====================================================

print("Loading Embedding Model...")

model = SentenceTransformer(MODEL_NAME)

print("Model Loaded Successfully.")

# =====================================================
# CREATE CHROMADB
# =====================================================

client = chromadb.PersistentClient(path=DB_FOLDER)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)

# =====================================================
# CLEAR OLD DATA (Optional)
# =====================================================

try:
    existing = collection.get()

    if len(existing["ids"]) > 0:
        collection.delete(ids=existing["ids"])

except:
    pass

# =====================================================
# LOAD DOCUMENTS
# =====================================================

documents = []

ids = []

metadatas = []

for filename in sorted(os.listdir(DOCS_FOLDER)):

    if filename.endswith(".txt"):

        filepath = os.path.join(
            DOCS_FOLDER,
            filename
        )

        with open(filepath, "r", encoding="utf-8") as f:

            text = f.read()

        doc_id = filename.replace(".txt", "")

        documents.append(text)

        ids.append(doc_id)

        metadatas.append({

            "source": filename

        })

print(f"\nLoaded {len(documents)} Documents.")

# =====================================================
# CREATE EMBEDDINGS
# =====================================================

print("\nGenerating Embeddings...")

embeddings = model.encode(
    documents
).tolist()

print("Embeddings Created.")

# =====================================================
# STORE IN CHROMADB
# =====================================================

collection.add(

    ids=ids,

    documents=documents,

    embeddings=embeddings,

    metadatas=metadatas

)

print("\nStored Successfully in ChromaDB")

print("Collection :", COLLECTION_NAME)

print("Documents  :", collection.count())

print("\nFinished.")