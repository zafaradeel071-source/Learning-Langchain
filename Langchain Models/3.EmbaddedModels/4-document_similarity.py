from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

document = [
    "Babar Azam  Modern-day batting star known for his elegant stroke play and consistency.",
    "Imran Khan  Legendary all-rounder who led Pakistan to its first World Cup victory in 1992.",
    "Wasim Akram The “Sultan of Swing,” famous for his deadly fast bowling and reverse swing.",
    "Shahid Afridi  Explosive all-rounder known for his aggressive batting and leg-spin bowling.",
    "Younis Khan  One of Pakistans greatest Test batsmen, known for his discipline and leadership"
]

query = "Who is a Baber Aazam?"

query_embedding = embedding.embed_query(query)
doc_embedding = embedding.embed_documents(document)

scores = cosine_similarity([query_embedding],doc_embedding)[0]

index, score = sorted(list(enumerate(scores)),key=lambda x:x[1])[-1]

print (query)
print (document[index])
print ("Similarity score is :",score)
