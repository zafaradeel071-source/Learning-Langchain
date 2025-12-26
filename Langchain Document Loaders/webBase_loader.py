from langchain_community.document_loaders import WebBaseLoader
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

Prompte = PromptTemplate(
    template="Answer the following question \n {question} from  the following text \n {text}",
    input_variables=["question","text"]
)

parser = StrOutputParser()



url = "https://www.flipkart.com/search?q=apple+macbook&sid=6bo%2Cb5g&as=on&as-show=on&otracker=AS_QueryStore_OrganicAutoSuggest_2_7_na_na_na&otracker1=AS_QueryStore_OrganicAutoSuggest_2_7_na_na_na&as-pos=2&as-type=RECENT&suggestionId=apple+macbook%7CLaptops&requestId=55a293d7-fc98-4cd2-bcd3-0b5d04c4584c&as-searchtext=apple%20m"
loader = WebBaseLoader(url)

docs = loader.load()


chain = Prompte | model | parser

print (chain.invoke({"question": "What is the product we are talking about?","text": docs[0].page_content})) 