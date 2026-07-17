import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

# nomic-embed-text produces 768-dimensional vectors.
EMBEDDING_DIMENSION = 768


def ensure_index(index_name: str) -> None:
    """Create the Pinecone index at the right dimension if it does not exist."""
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    if index_name in [idx["name"] for idx in pc.list_indexes()]:
        existing_dim = pc.describe_index(index_name).dimension
        if existing_dim != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Index '{index_name}' has dimension {existing_dim}, but the "
                f"embedding model needs {EMBEDDING_DIMENSION}. Point INDEX_NAME "
                f"at a new index name (it will be auto-created) or delete the old one."
            )
        return

    print(f"creating index '{index_name}' (dim={EMBEDDING_DIMENSION})...")
    pc.create_index(
        name=index_name,
        dimension=EMBEDDING_DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

if __name__ == '__main__':
    print("Ingesting...")
    loader = TextLoader("/Users/estrasman/Desktop/maccabi_haifa.rtf")
    document = loader.load()

    print("splitting...")
    text_splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=10)
    texts = text_splitter.split_documents(document)
    print(f"created {len(texts)} chunks")

    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    index_name = os.environ["INDEX_NAME"]
    ensure_index(index_name)

    print("ingesting...")
    PineconeVectorStore.from_documents(
        texts, embeddings, index_name=index_name
    )
    print("finish")