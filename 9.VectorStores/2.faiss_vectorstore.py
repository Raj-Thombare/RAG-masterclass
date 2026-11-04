from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

texts = [
    "Rohit Sharma is an Indian international cricketer known for his elegant batting style and ability to score big runs.",
    "Rohit Sharma is famous for his powerful pull shot, which he often uses to hit fast bowlers toward the boundary.",
    "Rohit Sharma has scored three double centuries in One Day International cricket, making him one of the greatest ODI batters.",
    "Rohit Sharma captained India to victory in the 2024 ICC Men's T20 World Cup.",
    "Rohit Sharma is known as the Hitman because of his ability to hit sixes and score centuries consistently.",
    "Cricket is a bat-and-ball sport played between two teams, with each team usually consisting of eleven players.",
    "In cricket, a batter tries to score runs by hitting the ball while the bowling team attempts to dismiss the batter.",
    "A cricket match can be played in Test, One Day International, or Twenty20 format, each having different rules and durations.",
    "A century in cricket means that a batter has scored at least one hundred runs in a single innings.",
    "Fast bowlers use speed, swing, and seam movement to challenge batters, while spin bowlers use rotation to deceive them.",
]

model_name = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(model_name=model_name)
vector_store = FAISS.from_texts(texts=texts, embedding=embeddings)

result = vector_store.similarity_search("What is known as Hitman?", k=1)
print(result)
