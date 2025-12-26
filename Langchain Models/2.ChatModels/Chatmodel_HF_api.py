from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from  dotenv import load_dotenv


load_dotenv()


llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mixtral-8x7B-Instruct-v0.1",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

response = model.invoke("what is a capital of China?")

print (response.content)