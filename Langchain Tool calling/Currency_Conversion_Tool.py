from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.tools import tool, InjectedToolArg
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import requests
from typing import Annotated
import json

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

# create Tool

@tool
def get_conversion_factor(base_currency: str, target_currency: str) -> float:
    """
    This function fetches the currency conversion factor between a given base currency and a target conversion
    """
    url = f"https://v6.exchangerate-api.com/v6/4715d914d5fc9eb5314311ff/pair/{base_currency}/{target_currency}"

    response = requests.get(url)

    return response.json()

@tool
def convert(base_currency_value: int, conversion_rate:Annotated[float,InjectedToolArg]) -> float:
    """
    Given a currency conversion rate this function calculates the target currency value from a given base curreny value.
    """
    return base_currency_value * conversion_rate


# Tool binding

llm_with_tools = model.bind_tools([get_conversion_factor,convert])

# Tool calling

message = [HumanMessage("What is conversion factor between EUR and PKR,and based on that can you convert 10 eur to pkr")]

ai_message = llm_with_tools.invoke(message)

message.append(ai_message)
       

for tool_call in ai_message.tool_calls:
    # excute the first tool and get the value of conversion rate
    if tool_call["name"] == "get_conversion_factor":
        tool_message1 = get_conversion_factor.invoke(tool_call)
        # fetch the conversion rate
        conversion_rate = json.loads(tool_message1.content)["conversion_rate"]
        # append this tool message to message list
        message.append(tool_message1)
    # excute the second tool using the conversion rate from tool 1
    if tool_call["name"] == "convert":
        # fetch current arg
        tool_call['args']['conversion_rate'] = conversion_rate
        tool_message2 = convert.invoke(tool_call)
        message.append(tool_message2)

print (llm_with_tools.invoke(message).content)