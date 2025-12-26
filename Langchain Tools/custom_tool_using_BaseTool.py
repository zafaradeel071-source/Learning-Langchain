from langchain_community.tools import BaseTool
from pydantic import BaseModel,Field
from typing import Type

class MultiplyInput(BaseModel):

    a : int = Field(required=True,description="The first number is add")
    b : int = Field(required=True,description="The second number is add")

class MultiplyTool(BaseTool):
    name: str = "multiply" 
    description: str = "multiplytow number"
    args_schema: type[BaseModel] = MultiplyInput



    def _run(self,a:int, b:int)->int:
     return a*b 

multiply_tool = MultiplyTool()

result = multiply_tool.invoke({'a':3, 'b':3})

print(result)
print(multiply_tool.name)
print(multiply_tool.description)

print(multiply_tool.args)