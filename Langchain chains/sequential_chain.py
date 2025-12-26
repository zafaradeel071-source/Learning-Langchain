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

Prompte1 = PromptTemplate(
    template="Generate a detialed report about {topic}",
    input_variables=["topic"]
)

Prompte2 = PromptTemplate(
    template="Generate the 5 points Summarize the following text . \n {text}",
    input_variables={"text"}
)

parser = StrOutputParser()

chain = Prompte1 | model | parser | Prompte2 | model | parser

result = chain.invoke({"topic":"Pakistan places"})

print (result)

