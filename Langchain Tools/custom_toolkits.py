from langchain_core.tools import tool

@tool
def multiply(a:int, b:int)->int:
    """Multiply two number"""
    return a*b 

@tool
def add(a:int, b:int)->int:
    """Add two number"""
    return a+b 

class MathToolkits:

    def get_tools(self): 
        return [multiply,add]
    
toolkit = MathToolkits()
tools = toolkit.get_tools()


for tool in tools:
    print (tool.name,"=>",tool.description)