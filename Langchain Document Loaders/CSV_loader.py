from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path="social_network_ads_short.csv")

docs = loader.load()

print (len(docs))
print (type(docs[0]))