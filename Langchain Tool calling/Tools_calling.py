from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import requests

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

# create 
@tool
def multiply(a:int, b:int)->int:
    """Given two number a and b this returns their product"""
    return a*b


# tool binding

llm_with_tool = model.bind_tools([multiply])

query = HumanMessage("can you multiply 3 with 10")

result = llm_with_tool.invoke("can you multiply 3 with 10")

tool_result = multiply.invoke(result.tool_calls[0])

message = [query,result,tool_result]



print(llm_with_tool.invoke(message))

