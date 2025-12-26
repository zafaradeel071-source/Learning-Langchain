from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.schema import Document
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_classic.retrievers.multi_query import MultiQueryRetriever 
from dotenv import load_dotenv


documents = [
    Document(
        page_content="Regular exercise improves cardiovascular health and boosts energy levels.",
        metadata={"topic": "h1"}
    ),
    Document(
        page_content="A balanced diet with fruits and vegetables supports long-term wellness.",
        metadata={"topic": "h2"}
    ),
    Document(
        page_content="Quality sleep is essential for mental clarity, mood stability, and recovery.",
        metadata={"topic": "h3"}
    ),
    Document(
        page_content="Staying hydrated helps maintain digestion, skin health, and overall function.",
        metadata={"topic": "h4"}
    ),
    Document(
        page_content="Stress management through mindfulness can improve emotional well-being.",
        metadata={"topic": "h5"}
    )
]

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)



embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = FAISS.from_documents(
    documents=documents,
    embedding=embedding
)

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=vector_store.as_retriever(search_kwargs={"k":3}),
    llm=model
)


query = "How to improve energy levels and maintain balance ?"

result = multi_query_retriever.invoke(query)

for i, doc in enumerate(result):
    print (f"\n ---result {i+1} ---")
    print (doc.page_content)