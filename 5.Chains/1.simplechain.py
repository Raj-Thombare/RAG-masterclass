from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGroq(model_name="openai/gpt-oss-120b")

prompt = PromptTemplate(
    template="Generate 3 facts about the topic {topic}", input_variables=["topic"]
)

parser = StrOutputParser()

chain = prompt | model | parser

response = chain.invoke({"topic": "cricket"})
print(response)
