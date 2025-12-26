from langchain_text_splitters import MarkdownTextSplitter

text = """
# LangChain Documentation
  
  ## Introduction
  
  LangChain is a framework for developing applications powered by language models. It enables applications that:
  - **Are context-aware**: Connect a language model to sources of context
  - **Reason**: Take action based on outputs of a language model
  
  ### Key Features
  
  1. **Components**: LangChain provides standard, extendable interfaces and integrations for:
     - Models
     - Prompts
     - Memory
     - Indexes
     - Chains
     * Agents
  
  2. **Off-the-shelf chains**: Common use cases with a single line of code:
     - Document QA
     - Chat
     - Analysis
  
  ## Getting Started
  
  ### Installation
  
  You can install LangChain using pip:
  ```bash
  pip install langchain
  ```
  
  Or using npm:
  ```bash
  npm install langchain
  ```
  
  ### Quick Example
  
  Here's a simple example using LangChain:
  
  ```python
  from langchain.llms import OpenAI
  from langchain.chains import LLMChain
  from langchain.prompts import PromptTemplate
  
  # Initialize the LLM
  llm = OpenAI(temperature=0.9)
  
  # Create a prompt template
  prompt = PromptTemplate(
      input_variables=["product"],
      template="What is a good name for a company that makes {product}?"
  )
  
  # Create a chain
  chain = LLMChain(llm=llm, prompt=prompt)
  
  # Run the chain
  print(chain.run("eco-friendly water bottles"))
  ```
  
  ## Best Practices
  
  1. Always handle API rate limits
  2. Use appropriate temperature settings
  3. Implement error handling
  4. Cache responses when possible
  
  ---
  
  > **Note**: This documentation is for demonstration purposes only.
  
  For more information, visit [LangChain's official documentation](https://docs.langchain.com).
"""

splitter = MarkdownTextSplitter(
    chunk_size=320,
    chunk_overlap=0
)

chunks = splitter.split_text(text)

print (len(chunks))
print (chunks[1])