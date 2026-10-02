from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("cover-letter.pdf")
doc = loader.load()
print(doc[0])
print(doc[0].page_content)
print(doc[0].metadata)
