from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b")

string_parser = StrOutputParser()

## 1. AI Sentiment Analysis

# class Feedback(BaseModel):
#     sentiment: Literal["positive", "negative"] = Field(
#         description="The sentiment for the feedback must be either positive or negative"
#     )


# sentiment_parser = PydanticOutputParser(pydantic_object=Feedback)

# sentiment_prompt = PromptTemplate(
#     template="classify the sentiment of the following text into positive or negative based on {feedback} {format_instruction}",
#     input_variables=["feedback"],
#     partial_variables={"format_instruction": sentiment_parser.get_format_instructions},
# )

# sentiment_classifier_chain = sentiment_prompt | llm | sentiment_parser

# positive_response_prompt = PromptTemplate(
#     template="write an appropriate response to this positive feedback {feedback}",
#     input_variables=["feedback"],
# )

# negative_response_prompt = PromptTemplate(
#     template="write an appropriate response to this negative feedback {feedback}",
#     input_variables=["feedback"],
# )

# response_router = RunnableBranch(
#     (
#         lambda x: x.sentiment == "positive",
#         positive_response_prompt | llm | string_parser,
#     ),
#     (
#         lambda x: x.sentiment == "negative",
#         negative_response_prompt | llm | string_parser,
#     ),
#     RunnableLambda(lambda x: "No valid sentiment found"),
# )

# feedback_response_chain = sentiment_classifier_chain | response_router
# final_response = feedback_response_chain.invoke(
#     {"feedback": "This is a very beautiful place"}
# )
# print(final_response)

## 2. AI customer-support Chatbot
# refund, technical & general support chain


def log_chain(chain_name):
    print(f"Executing: {chain_name}")


refund_prompt = PromptTemplate(
    template="Help the customer with their refund: {question}",
    input_variables=["question"],
)

technical_prompt = PromptTemplate(
    template="Help the customer with their technical issue: {question}",
    input_variables=["question"],
)

general_prompt = PromptTemplate(
    template="Answer this general customer question: {question}",
    input_variables=["question"],
)

refund_chain = (
    RunnableLambda(lambda x: log_chain("Refund Chain"))
    | refund_prompt
    | llm
    | string_parser
)
technical_chain = (
    RunnableLambda(lambda x: log_chain("Technical Chain"))
    | technical_prompt
    | llm
    | string_parser
)
general_chain = (
    RunnableLambda(lambda x: log_chain("General Chain"))
    | general_prompt
    | llm
    | string_parser
)

branch = RunnableBranch(
    (lambda x: "refund" in x["question"].lower(), refund_chain),
    (lambda x: "error" in x["question"].lower(), technical_chain),
    general_chain,
)

response = branch.invoke({"question": "What are your business hours?"})
print(response)