from langchain_community.document_loaders import TextLoader
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

Prompte = PromptTemplate(
    template="Write a summury for the  follwing poem \n {poem}",
    input_variables=["poem"]
)

parser = StrOutputParser()
loader = TextLoader("cricket.txt")

documents = loader.load()


print (len(documents))
print (type(documents[0]))

chain = Prompte | model | parser

print (chain.invoke({"poem": documents[0].page_content}))