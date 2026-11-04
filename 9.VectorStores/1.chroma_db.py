from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

model_name = "sentence-transformers/all-MiniLM-L6-v2"

texts = [
    "Large language models are trained on massive datasets",
    "large language models(llms) are particularly trained using transformers",
    "chroma is a lightweight vector storeused in langchain",
    "embeddings convert text into numerical representation",
]

embedding = HuggingFaceEmbeddings(model_name=model_name)

vector_store = Chroma.from_texts(
    texts=texts,
    embedding=embedding,
    collection_name="langchain_chroma_demo",
    persist_directory="./chroma_data",
)

query = "Tell me more about Chroma?"

result = vector_store.similarity_search(query=query, k=2)
print(result)
