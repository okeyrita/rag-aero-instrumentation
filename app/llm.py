from groq import Groq
from app.config import LLM_API_KEY

client = Groq(api_key=LLM_API_KEY)


def generate_answer(query: str, context: str) -> str:
    prompt = f"""Ответь на вопрос, используя только контекст ниже. Если ответа нет в контексте — скажи, что не знаешь.

Контекст:
{context}

Вопрос: {query}
Ответ:"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    return response.choices[0].message.content
