from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.schema import Document
import sentence_transformers 

docs1 = Document(
    page_content="Babar Azam is one of the most consistent batsmen in the PSL. "
            "He is known for his classy cover drives, calm batting style, "
            "and holds the record for most runs in PSL history.",
    matadata={"team": "Peshawar Zalmi"}
)

docs2 = Document(
    page_content= "Shaheen Shah Afridi is a world-class fast bowler famous for "
            "his swinging yorkers, aggressive captaincy, and match-winning "
            "performances, leading Lahore to back-to-back PSL titles.",
    matadata={"team": "Lahore Qalandars"}
)


docs3 = Document(
    page_content="Mohammad Rizwan is a dependable wicketkeeper-batsman known "
            "for his consistent scoring, leadership qualities, and his "
            "role in making Multan Sultans a top PSL team.",
    matadata={"team": "Lahore Qalandars"}
)

docs4 = Document(
    page_content="Shadab Khan is one of Pakistan's best all-rounders. "
            "In PSL he contributes with both bat and leg-spin bowling, "
            "and also serves as captain of Islamabad United.",
    matadata={"team": "Islamabad United"}
)

docs5 = Document(
    page_content="Sarfaraz Ahmed is a passionate leader and long-time captain "
            "of Quetta Gladiators. His aggressive style and smart decisions "
            "have taken the team to multiple PSL finals.",
    matadata={"team": "Quetta Gladiators"}
)

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

docs = [docs1, docs2, docs3, docs4, docs5]

vector_store = Chroma(
    embedding_function=embedding,
    persist_directory="chroma_db",
    collection_name="sample"
)


print (vector_store.add_documents(docs))

vector_store.get(include=["embeddings","documents","metadatas"])

similar = vector_store.similarity_search(
    query="Who amongs these are the bowler?",
    k=1
)


similar_score = vector_store.similarity_search_with_score(
    query="Who amongs these are the bowler?",
    k=2
)

similar_teams = vector_store.similarity_search_with_score(
    query="",
    filter={"team": "Lahore Qalandars"}
)


updated_docs2 = Document(
    page_content="Sirfriz Ahmed is a possionate leader and long-time captan ",
    matadata={"team":"Quetta Gladiators"}
)

vector_store.update_document(document_id="921ac700-bb6a-444a-86fe-2a5027b49069", document=updated_docs2)

print (vector_store.get(include=["embeddings","documents","metadatas"]))

vector_store.delete(ids="921ac700-bb6a-444a-86fe-2a5027b49069")