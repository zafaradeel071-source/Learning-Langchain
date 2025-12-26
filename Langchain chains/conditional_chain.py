from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal
import grandalf



load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

parser = StrOutputParser()

class feedback(BaseModel):

    sentiment: Literal["positive","negative"] = Field(description="Give the sentiment of the feedback")

parser1 = PydanticOutputParser(pydantic_object=feedback)    

Prompte1 = PromptTemplate(
    template="Classify the sentiment of the following feedback text into positive or negative \n {feedback} \n {format_instructions}",
    input_variables=["feedback"],
    partial_variables={"format_instructions": parser1.get_format_instructions()}
)

classifier_chain = Prompte1 | model | parser1

Prompte2 = PromptTemplate(
    template="Write a appropriate response to this positive feedback \n {feedback}",
    input_variables=["feedback"]
)

Prompte3 = PromptTemplate(
    template="Write a appropriate response to this negative feedback \n {feedback}",
    input_variables=["feedback"]
)

branch_chain = RunnableBranch(
    (lambda x:x.sentiment == "positive", Prompte2 | model | parser),
    (lambda x:x.sentiment == "negative", Prompte3 | model | parser),
    RunnableLambda(lambda x: "could not find sentiment")
)

chain = classifier_chain | branch_chain

print (chain.invoke({"feedback":"This is a best phone"}))

chain.get_graph().print_ascii()

