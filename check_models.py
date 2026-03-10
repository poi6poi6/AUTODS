import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
print("OPENAI_API_KEY exists:", bool(api_key))

client = OpenAI(api_key=api_key)

models = client.models.list()
for m in models.data:
    print(m.id)