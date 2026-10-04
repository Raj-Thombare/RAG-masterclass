from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("cover-letter.pdf")
docs = loader.load()

splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separator="\n",
)
chunks = splitter.split_documents(docs)
# print(chunks[1].page_content)

# for chunk in chunks:
#     print(chunk.page_content, end="\n")
# print(len(chunks))

text = """LangChain is a framework.
It helps build LLM applications.
It provides document loaders.
It provides retrievers.
It provides prompt templates."""

result = splitter.split_text(text)
print(result)
