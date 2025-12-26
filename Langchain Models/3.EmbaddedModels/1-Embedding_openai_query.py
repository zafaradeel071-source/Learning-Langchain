from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-large",dimensions=32)

result = embeddings.embed_query("The price of coffee in new york is $5")

print (str(result))