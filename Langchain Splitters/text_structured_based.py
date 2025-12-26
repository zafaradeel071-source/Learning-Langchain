from langchain_classic.text_splitter import RecursiveCharacterTextSplitter

text = """
Space exploration is a remarkable journey that pushes the boundaries of human knowledge and imagination, allowing us to discover the mysteries of distant planets, moons, and galaxies beyond our own. Through powerful telescopes, robotic probes, and manned missions, scientists uncover clues about the origins of the universe, the possibility of extraterrestrial life, and the future of human settlement beyond Earth. Each mission expands our understanding of cosmic phenomena like black holes, solar winds, and asteroid formations, while inspiring new technologies that benefit life on our planet. Ultimately, space exploration represents humanity’s endless curiosity and determination to explore the unknown.
"""


splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=0,
)

chunks = splitter.split_text(text)
print (chunks)