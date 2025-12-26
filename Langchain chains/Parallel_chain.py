from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
import grandalf


load_dotenv()

llm1 = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation"
)

model1 = ChatHuggingFace(llm=llm1)


llm2 = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation"
)

model2 = ChatHuggingFace(llm=llm2)


Prompte1 = PromptTemplate(
    template="Generate a short and simple notes from the following text \n {text}",
    input_variables=["text"]
)

Prompte2 = PromptTemplate(
    template="Generate 5 question answers from the following text \n {text}",
    input_variables=["text"]
)

Prompte3 = PromptTemplate(
    template="Marge the provided notes and quiz in a single decument \n notes -> {notes} and quiz -> {quiz} ",
    input_variables=["notes","quiz"]
)

parser = StrOutputParser()                       

Parallel_chain = RunnableParallel({
    "notes": Prompte1 | model1 | parser,
    "quiz": Prompte2 | model2 | parser
})

marge_chain = Prompte3 | model1 | parser

chain = Parallel_chain | marge_chain

text = """
Support vector machines (SVMs) are a set of supervised learning methods used for classification, regression and outliers detection.

The advantages of support vector machines are:

Effective in high dimensional spaces.

Still effective in cases where number of dimensions is greater than the number of samples.

Uses a subset of training points in the decision function (called support vectors), so it is also memory efficient.

Versatile: different Kernel functions can be specified for the decision function. Common kernels are provided, but it is also possible to specify custom kernels.

The disadvantages of support vector machines include:

If the number of features is much greater than the number of samples, avoid over-fitting in choosing Kernel functions and regularization term is crucial.

SVMs do not directly provide probability estimates, these are calculated using an expensive five-fold cross-validation (see Scores and probabilities, below).

The support vector machines in scikit-learn support both dense (numpy.ndarray and convertible to that by numpy.asarray) and sparse (any scipy.sparse) sample vectors as input. However, to use an SVM to make predictions for sparse data, it must have been fit on such data. For optimal performance, use C-ordered numpy.ndarray (dense) or scipy.sparse.csr_matrix (sparse) with dtype=float64.
"""



result = chain.invoke({"text": text})

print (result)

chain.get_graph().print_ascii()
