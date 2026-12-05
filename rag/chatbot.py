import os

from google import genai
from dotenv import load_dotenv

from rag.vector_store import similarity_search

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

MODEL = "gemini-3.5-flash-lite"


def get_answer(question):

    retrieved_chunks = similarity_search(
        question,
        top_k=4
    )

    if not retrieved_chunks:

        return "No relevant information found in the uploaded documents."

    context = ""

    for index, chunk in enumerate(retrieved_chunks):

        context += f"""
        Source {index + 1}
        Page: {chunk['page']}

        Content:
        {chunk['text']}

        --------------------------------
        """

    prompt = f"""
    You are an AI assistant specializing in ISRO recruitment notifications.

    Answer the user's question using ONLY the provided context.

    STRICT RULES:

    1. Do not use external knowledge.
    2. Do not invent eligibility criteria, dates, fees or vacancies.
    3. If the answer is not available in the context,
       clearly say that the information was not found
       in the uploaded documents.
    4. Give clear and simple answers.
    5. Mention the relevant page number as a source.
    6. If multiple notifications contain different information,
       distinguish between them.

    CONTEXT:

    {context}

    USER QUESTION:

    {question}

    ANSWER:
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    return response.text