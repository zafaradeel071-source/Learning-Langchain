from langchain_core.prompts import ChatPromptTemplate


chat_template = ChatPromptTemplate([
    ("system","You are helpful {domain} expert."),
    ("human","Explain a simple terms, what is {topic}")
])

prompte = chat_template.invoke({"domain":"cricket","topic":"dusra"})

print (prompte)