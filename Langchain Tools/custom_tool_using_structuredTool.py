from langchain_community.tools import StructuredTool
from pydantic import BaseModel, Field

class MultiplyInput(BaseModel):

    a : int = Field(required=True,description="The first number is add")
    b : int = Field(required=True,description="The second number is add")


def multiply_func(a:int, b:int)->int:
    return a*b 

multiply_tool = StructuredTool.from_function(
    func=multiply_func,
    name="multiply",
    description="Multiply tow number",
    args_schema=MultiplyInput
)

result = multiply_tool.invoke({"a":3,"b":5})

print (result)
print (multiply_tool.name)