from groq import Groq
from app.config import GROQ_API_KEY

client = Groq(api_key=GROQ_API_KEY)


def generate_answer(query: str, context: str) -> str:
    prompt = f"""
Answer the question using only the context below. If there is no answer,
please indicate that there is insufficient information to answer.
Context: {context}
Question: {query}
Answer:"""
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return response.choices[0].message.content
