from langchain_text_splitters import PythonCodeTextSplitter

text = """
def calculate_fibonacci(n):
      if n <= 0:
          return []
      elif n == 1:
          return [0]
      
      sequence = [0, 1]
      while len(sequence) < n:
          sequence.append(sequence[-1] + sequence[-2])
      
      return sequence
  
  def main():
      result = calculate_fibonacci(10)
      print("Fibonacci sequence:", result)
      
      print("Empty sequence:", calculate_fibonacci(0))
      print("Single element:", calculate_fibonacci(1))
  
  if __name__ == "__main__":
      main()
"""

splitter = PythonCodeTextSplitter(
    chunk_size=78,
    chunk_overlap=0
)

chunks = splitter.split_text(text)

print (len(chunks))
print (chunks[1])