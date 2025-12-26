from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.schema import Document




documents = [
    Document(page_content="Langchain is help to developers build LLM applications."),
    Document(page_content="chroma is a vector database optimized for LLM-based search."),
    Document(page_content="Embeddings convert text into high-dimensional vectors."),
    Document(page_content="openai provides powerful embedding models."),
    Document(page_content="MMR is search most relevant documents about qurey"),
    Document(page_content="Langchain is supports chroma, FAISS and more. "),
]

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = FAISS.from_documents(
    documents=documents,
    embedding=embedding
)

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 3,"lambda_mult":0.5}
)

query = "What are the component langchain?"

result = retriever.invoke(query)

for i, doc in enumerate(result):
    print (f"\n ---result {i+1} ---")
    print (doc.page_content)