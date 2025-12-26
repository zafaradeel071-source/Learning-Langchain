from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

def word_count(text):
    return len(text.split())

Prompte = PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=["topic"]
)


parser = StrOutputParser()

joke_gen_chain = RunnableSequence(Prompte, model, parser)


Parallel_chain = RunnableParallel({
    "joke": RunnablePassthrough(),
    "word_count": RunnableLambda(word_count)
})

final_chain = RunnableSequence(joke_gen_chain, Parallel_chain)

result = final_chain.invoke({"topic":"cricket"})

final_result = (f"joke: {result}\n Word count: {result['word_count']}")

print (final_result)