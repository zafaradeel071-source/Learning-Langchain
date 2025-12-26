from langchain_community.tools import DuckDuckGoSearchRun, ShellTool

search_tool = DuckDuckGoSearchRun()

result = search_tool.invoke("Today news")

shell_tool = ShellTool()

result = shell_tool.invoke("ls")

print (result)