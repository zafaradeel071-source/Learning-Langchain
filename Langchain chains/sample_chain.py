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

Prompt = PromptTemplate(
    template="Generate five interesting facts about {topic}.",
    input_variables=["topic"]
)

parser = StrOutputParser()

chain = Prompt | model | parser

result = chain.invoke({"topic":"Space Exploration"})

print (result)

chain.get_graph().print_ascii()