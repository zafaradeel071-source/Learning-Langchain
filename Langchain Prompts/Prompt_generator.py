from langchain_core.prompts import PromptTemplate

# template

template = PromptTemplate(
   template="""
Plase summarize the research paper titled "{paper_input}" with the following spacifications:
Explanation Style: {style_input}
Explanation Length: {length_input}
""",
input_variables=['paper_input','style_input','length_input'],
validate_template=True
)

template.save("template.json")