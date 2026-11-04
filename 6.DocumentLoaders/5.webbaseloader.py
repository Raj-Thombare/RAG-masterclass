from langchain_community.document_loaders import WebBaseLoader
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()

model = ChatGroq(model_name="qwen/qwen3.8-27b")

prompt = PromptTemplate(
    template="answer the following question {question} from the following {text}",
    input_variables=["question", "text"],
)

url = "https://www.indiatoday.in/sports/cricket/story/ind-beat-wi-rohit-sharma-explains-joyous-100-celebration-personal-3006953-2026-09-30"

loader = WebBaseLoader(url)
docs = loader.load()

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke(
    {"question": "What is the article is about?", "text": docs[0].page_content}
)
print(result)
