from langchain_text_splitters import SemanticChunker
from langchain_community.embeddings import HuggingFaceEmbeddings


emb_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# --------------------------------------
# 3. SEMANTIC CHUNKER
# --------------------------------------
chunker = SemanticChunker(
    embeddings=emb_model,
    breakpoint_threshold_type="percentile",   # semantic break threshold
    breakpoint_threshold_amount=1           # 95% meaning difference → new chunk
)

# --------------------------------------
# 4. YOUR LONG TEXT
# --------------------------------------
text = """
Space exploration provides new insights about planets, stars, and galaxies.
Scientists use advanced computing tools to analyze cosmic data.
Python is widely used in data processing, machine learning, and automation.
C++ is used where high performance and hardware-level control is required.
Both languages contribute to space missions and scientific research.
"""

# --------------------------------------
# 5. SPLIT INTO SEMANTIC CHUNKS
# --------------------------------------
chunks = chunker.split_text(text)

print (len(chunks))
print (chunks)
