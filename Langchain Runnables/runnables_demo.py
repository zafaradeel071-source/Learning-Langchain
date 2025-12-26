import random
from abc import ABC, abstractmethod

class Runnable(ABC):

    @abstractmethod
    def invoke(self, input_data):
        pass



class NikliLLM(Runnable):

    def __init__(self):
        print ("LLM created")
    
    def invoke(self, input_data):
             
        response_list = [
            "Delhi is the capital of india.",
            "IPL is cricket league in india.",
            "AI stant for artificial intelligence."
        ]

        return {"response":random.choice(response_list)}
            


    def Predict(self, prompt):

        response_list = [
            "Delhi is the capital of india.",
            "IPL is cricket league in india.",
            "AI stant for artificial intelligence."
        ]

        return {"response":random.choice(response_list)}
    
class Niklipromptetemplate(Runnable):

    def __init__(self,template,input_variables):
        self.template = template
        self.input_variables = input_variables

    def invoke(self, input_dict):
        return self.template.format(**input_dict)


    def format(self,input_dict):

        return self.template.format(**input_dict)


class Niklichain:

    def __init__(self,llm,Prompte):
        self.llm = llm
        self.Prompte = Prompte
        
    def run(self,input_dict):

        final_prompte = self.Prompte.format(input_dict)
        result = self.llm.Predict(final_prompte)

        return result["response"]

class NokliStrOutputParser(Runnable):

    def __init__(self):
        pass

    def invoke(self, input_data):
        return input_data["response"]




class RunnableConnector(Runnable):

    def __init__(self,runnable_list):
        self.runnable_list = runnable_list

    def invoke(self, input_data):
        
        for runnable in self.runnable_list:
            input_data = runnable.invoke(input_data)
        
        return input_data

template1 = Niklipromptetemplate(
    template="Write a joke about {topic}",
    input_variables=["topic"]
)

template2 = Niklipromptetemplate(
    template="Explain the following joke {response}",
    input_variables=["response"]
)
        

llm = NikliLLM()

parser = NokliStrOutputParser()

chain1 = RunnableConnector([template1,llm])
chain2 = RunnableConnector([template2,llm,parser])


final_chain = RunnableConnector([chain1,chain2])

print (final_chain.invoke({"topic":"circket"}))