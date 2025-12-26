from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.schema import Document
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from dotenv import load_dotenv



documents = [

    # 1️⃣ Technology + Environment
    Document(
        page_content=(
            "Artificial Intelligence is accelerating automation and changing global industries, "
            "while environmental challenges like climate change demand cleaner and more sustainable technologies."
        ),
        metadata={"topics": ["technology", "environment"]}
    ),

    # 2️⃣ Health + Finance
    Document(
        page_content=(
            "Good physical health improves productivity and mental clarity, "
            "while strong financial literacy helps individuals make smarter decisions and reduce stress."
        ),
        metadata={"topics": ["health", "finance"]}
    ),

    # 3️⃣ Education + Psychology
    Document(
        page_content=(
            "Modern education focuses on critical thinking and creativity, "
            "while psychology explains how motivation, memory, and emotions influence learning outcomes."
        ),
        metadata={"topics": ["education", "psychology"]}
    ),

    # 4️⃣ History + Culture
    Document(
        page_content=(
            "Ancient civilizations shaped political and scientific foundations, "
            "while diverse cultures preserve traditions, languages, and unique artistic expressions."
        ),
        metadata={"topics": ["history", "culture"]}
    ),

    # 5️⃣ Sports + Nutrition
    Document(
        page_content=(
            "Professional athletes rely on discipline and skill development, "
            "while proper nutrition is essential for energy, recovery, and peak physical performance."
        ),
        metadata={"topics": ["sports", "nutrition"]}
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

based_retriever = vector_store.as_retriever(search_kwargs={"k":3})

compressor = LLMChainExtractor.from_llm(model)

compressor_retriever = ContextualCompressionRetriever(
    base_retriever=based_retriever,
    base_compressor=compressor
)


query = "What is culture"

result = compressor_retriever.invoke(query)

for i, doc in enumerate(result):
    print (f"\n ---result {i+1} ---")
    print (doc.page_content)