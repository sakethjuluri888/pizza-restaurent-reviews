from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

df = pd.read_csv("realistic_restaurant_reviews.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_location = "./chroma_db"
vector_store = Chroma(
    collection_name="restaurant_reviews",
    embedding_function=embeddings,
    persist_directory=db_location,
)

add_documents = not os.path.exists(db_location)
if add_documents:
    documents = []
    ids = []
    for i, row in df.iterrows():
        text = f"{row.get('Title', '')} {row.get('review', '')}".strip()
        if not text:
            continue
        document = Document(
            page_content=text,
            metadata={"rating": row.get("rating"), "date": row.get("date")},
            id=str(i),
        )
        ids.append(str(i))
        documents.append(document)

    if documents:
        vector_store.add_documents(documents=documents, ids=ids)

retriever = vector_store.as_retriever(search_kwargs={"k": 5})

