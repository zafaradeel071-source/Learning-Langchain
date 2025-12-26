from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel


load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)


Prompte1 = PromptTemplate(
    template="Generate a tweet about {topic}",
    input_variables=["topic"]
)

Prompte2 = PromptTemplate(
    template="Generate a Linkedin post about {topic}",
    input_variables=["topic"]
)

parser = StrOutputParser()

Parallel_chain = RunnableParallel({
    "tweet": RunnableSequence(Prompte1, model, parser),
    "Linkrdin": RunnableSequence(Prompte2, model, parser)
})

result = Parallel_chain.invoke({"topic":"AI"})

print(result["tweet"])
print(result["Linkrdin"])