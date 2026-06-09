from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb

# Initialize a persistent local database
client = chromadb.PersistentClient(path="./my_chroma_db")

collection = client.get_or_create_collection(
    name="RAG_Assistant",
    metadata={"hnsw:space": "cosine"} #measures how closely two items align semantically, ignoring differences in magnitude or scale
    )
# Load documents from the specified directory
DATA_PATH = r"data"
loader = PyPDFDirectoryLoader(DATA_PATH)
content = loader.load()

# Split the documents into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200)

chunks = text_splitter.split_documents(content)

#print(chunks[:1]) --checking the first chunk

# Add the chunks to the ChromaDB collection
for i, chunk in enumerate(chunks):
    collection.add(
        documents=[chunk.page_content],
        metadatas=[{"source": f"document_{i}"}],
        ids=[f"chunk_{i}"]
    )
print(f"Added {len(chunks)} chunks to the ChromaDB collection.")
