from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

text = [
    "The quick brown fox jumps over the lazy dog.",
    "I love programming in Python!",
    "Artifical Intelligence is a Future Technology."
]

vector = embedding.embed_documents(text)

print (str(vector))