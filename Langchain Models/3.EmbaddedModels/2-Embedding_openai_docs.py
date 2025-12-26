from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-large",dimensions=32)


documents = [
    "The cat sat on the mat",
    "Dogs are great pets",
    "I love programming in Python"
]

result = embeddings.embed_documents(documents)

print (str(result))