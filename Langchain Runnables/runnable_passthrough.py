from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

Prompte1 = PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=["topic"]
)

Prompte2 = PromptTemplate(
    template="Explain the following joke {text}",
    input_variables=["text"]
)


parser = StrOutputParser()

joke_gen_chain = RunnableSequence(Prompte1, model, parser)


Parallel_chain = RunnableParallel({
    "joke": RunnablePassthrough(),
    "explanation": RunnableSequence(Prompte2, model, parser)
})

final_chain = RunnableSequence(joke_gen_chain, Parallel_chain)

print (final_chain.invoke({"topic":"circket"}))