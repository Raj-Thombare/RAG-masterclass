from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b")

parser = StrOutputParser()

prompt1 = PromptTemplate(
    template="Generate a detailed report on the topic {topic}",
    input_variables=["topic"],
)

prompt2 = PromptTemplate(
    template="Generate a 3 point summary on given text {text}", input_variables=["text"]
)

chain = prompt1 | model | parser | prompt2 | model | parser
result = chain.invoke({"topic": "aliens"})
print(result)
