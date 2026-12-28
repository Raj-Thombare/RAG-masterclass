from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

# 1. load a pdf document
loader = PyPDFLoader("auditreport.pdf")
documents = loader.load()

# 2. split documents into chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
docs = text_splitter.split_documents(documents)

# 3. create embeddings
from langchain_huggingface import HuggingFaceEmbeddings

model_name = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(model=model_name)

# 4. store embeddings in vector database (chroma)
from langchain_chroma import Chroma

vector_store = Chroma.from_documents(
    documents=documents, embedding=embeddings, collection_name="rag_collection"
)

# 5. retriever
retriever = vector_store.as_retriever(
    search_type="mmr", search_kwargs={"k": 3, "lambda_mult": 0.25}
)

# 6. Initialize LLM
from langchain_groq import ChatGroq

llm = ChatGroq(model_name="openai/gpt-oss-120b")

# 7. create prompt template
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate(
    template="""
    You are an AI assistant. Use the following context to answer the question. If the answer is not present in the context, say you don't know.

    context: {context}
    question: {question}
    """,
    input_variables=["context", "question"],
)

# 8. OutputParser Definition
from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()

# 9. Build a RAG chain


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


rag_chain = (
    {"context": retriever | format_docs, "question": lambda x: x}
    | prompt
    | llm
    | parser
)

# 10. Ask a question
query = "what is this doc all about?"
response = rag_chain.invoke(query)
print(response)
