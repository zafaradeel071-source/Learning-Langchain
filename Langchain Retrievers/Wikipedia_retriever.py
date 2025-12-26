
from langchain_community.retrievers import WikipediaRetriever
from langchain_community.vectorstores import Chroma
from langchain_classic.schema import Document
import sentence_transformers 




documents = [
    Document(page_content="Langchain is help to developers build LLM applications."),
    Document(page_content="chroma is a vector database optimized for LLM-based search."),
    Document(page_content="Embeddings convert text into high-dimensional vectors."),
    Document(page_content="openai provides powerful embedding models."),
]

retriever = WikipediaRetriever(top_k_results=2, lang="en")

query = "India Pakistan relations"

docs = retriever.invoke(query)

print (docs)

for i, doc in enumerate(docs):
    print (f"\n ---result {i+1} ---")
    print (f"content: \n {doc.page_content}")