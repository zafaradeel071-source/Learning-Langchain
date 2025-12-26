from pydantic import BaseModel, EmailStr , Field
from typing import Optional

class student(BaseModel):

    name : str = "nitish"
    age : Optional[int] = None
    #email : EmailStr
    CGPA : float = Field(gt=0, lt=10, default=5, description="A decimal value of representing the CGPA of the student")

new_student = {"age": "24","email": "abc@gmail.com" }

Student = student(**new_student)

student_dict = dict(Student)

print (student_dict["age"])

student_json = Student.model_dump_json()

print (student_json)