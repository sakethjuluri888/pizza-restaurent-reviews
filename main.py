from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = ChatOllama(model="llama3.2")

template = """
You are an expert in answering questions about a pizza restaurant based on the reviews.
Answer in clear markdown with short paragraphs and bullet points when helpful.
Do not include technical metadata or code blocks.

Relevant reviews:
{reviews}

Question:
{question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    print("\n\n--------------------")
    question = input("Ask a question (q to quit): ")
    print("\n\n")
    if question.lower() == "q":
        break

    docs = retriever.invoke(question)
    review_text = "\n\n".join(doc.page_content for doc in docs)
    result = chain.invoke({"reviews": review_text, "question": question})
    answer = result.content if hasattr(result, "content") else result
    print(answer)
