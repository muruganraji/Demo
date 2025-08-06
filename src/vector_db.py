# src/vector_db.py

import os
import faiss
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from typing import List, Optional
from langchain.docstore.document import Document
from config import VECTOR_DB_PATH, EMBEDDING_MODEL, OPENAI_API_KEY

def create_and_save_vector_db(docs: List[Document]) -> Optional[FAISS]:
    """
    Creates a FAISS vector database from a list of documents and saves it locally.

    Args:
        docs: A list of LangChain Document objects.

    Returns:
        A FAISS vector store instance or None if an error occurs.
    """
    if not docs:
        print("Error: No documents provided to create the vector database.")
        return None

    try:
        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, openai_api_key=OPENAI_API_KEY)
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        split_docs = text_splitter.split_documents(docs)

        vector_db = FAISS.from_documents(split_docs, embeddings)
        vector_db.save_local(VECTOR_DB_PATH)
        print(f"VectorDB created and saved at '{VECTOR_DB_PATH}'")
        return vector_db
    except Exception as e:
        print(f"An error occurred during VectorDB creation: {e}")
        return None

def load_vector_db() -> Optional[FAISS]:
    """
    Loads an existing FAISS vector database from a local path.

    Returns:
        A FAISS vector store instance or None if it doesn't exist.
    """
    if not os.path.exists(VECTOR_DB_PATH):
        print("VectorDB not found. Please create it first.")
        return None

    try:
        embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, openai_api_key=OPENAI_API_KEY)
        # The allow_dangerous_deserialization flag is required for loading FAISS indexes.
        return FAISS.load_local(VECTOR_DB_PATH, embeddings, allow_dangerous_deserialization=True)
    except Exception as e:
        print(f"An error occurred while loading the VectorDB: {e}")
        return None

def add_to_vector_db(db: FAISS, docs: List[Document]) -> Optional[FAISS]:
    """
    Adds new documents to an existing FAISS vector store and saves it.

    Args:
        db: The existing FAISS instance.
        docs: A list of new Document objects to add.

    Returns:
        The updated FAISS instance or None on failure.
    """
    if not db or not docs:
        print("Error: Invalid database or document list provided for update.")
        return None
    try:
        db.add_documents(docs)
        db.save_local(VECTOR_DB_PATH)
        print(f"{len(docs)} new document(s) added to the VectorDB.")
        return db
    except Exception as e:
        print(f"An error occurred while updating the VectorDB: {e}")
        return None