from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.schema import Document
import sentence_transformers 


documents = [
    Document(page_content="Langchain is help to developers build LLM applications."),
    Document(page_content="chroma is a vector database optimized for LLM-based search."),
    Document(page_content="Embeddings convert text into high-dimensional vectors."),
    Document(page_content="openai provides powerful embedding models."),
]

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embedding,
    collection_name="My_collection"
)



retriever = vector_store.as_retriever(search_kwargs={"k": 2})

query = "What is chroma used to?"

result = retriever.invoke(query)

for i, doc in enumerate(result):
    print (f"\n ---result {i+1} ---")
    print (doc.page_content)