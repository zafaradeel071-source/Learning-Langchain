from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional ,Literal
from pydantic import BaseModel, Field

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

# schema 

class Review(BaseModel):
    
    key_themes: list[str] = Field(description="Write down all the key themes discussed in the review in a list")
    summary: str = Field(description="A brief summary of the review")
    sentiment: Literal["pos","neg"] = Field(description="Return the sentiment of review either as Positive, Negative or Neutral")
    pros: Optional[list[str]] = Field(default=None,description="Write down all the pros inside a list")
    cons: Optional[list[str]] = Field(default=None,description="Write down all the cons inside a list")
    name: Optional[str] = Field(default=None,description="Write the name of reviewer")


structured_output = model.with_structured_output(Review)

result = structured_output.invoke("""The phone has very refined hardware: titanium frame, ultra-thin bezels, new “Gorilla Armor 2” cover glass ceramic with anti-reflective and improved drop/scratch resistance. 
Reddit
droid-life.com
geekzone.co.nz
The display is a 6.9″ QHD+ Dynamic AMOLED with 120Hz refresh and LTPO (variable refresh), delivering top‐tier visuals. 
droid-life.com
Reviewers mention the weight feels better: one quoted “218g” vs “233g” in the prior model, meaning more comfort in hand. 
droid-life.com
+1It is built with top‐tier components (e.g., Snapdragon 8 Elite for Galaxy) and handles everything from multitasking to gaming smoothly. 
droid-life.com
Good thermal management with an enlarged vapor chamber. 
droid-life.comCamera “shutter lag” or slow capture in some situations: One reviewer noted that for moving subjects the shutter speed sometimes feels slow in auto mode; they had to switch to Pro mode to get crisp shots. 
droid-life.com
Charging speed is good, but perhaps not best‐in‐class compared to some rivals: While 45W wired charging is offered, competitors may have higher wattage. 
droid-life.com
The S Pen stylus, while included, may have fewer “extra” features this time around (depending on region) — some noted regressions. 
The Verge
Size is large: With a 6.9″ screen and “Ultra” form, it may be less comfortable for one‐hand use or if you prefer smaller phones. 
The Guardian
High cost: As with all flagship “Ultra” models, the price is premium. Some reviewers ask whether the incremental upgrades justify the cost for users of the immediate prior model. 
geekzone.co.nz
+1
review in nitih tech""")


print(result)