

from __future__ import annotations
from typing import Optional, List

import os
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

import config 


from graph_loader import MOVIES_DATA

def build_documents() -> list[Document]:
    docs = []
    
    for movie in MOVIES_DATA:
        content = (
            f"Title: {movie['title']}\n"
            f"Year: {movie['year']}\n"
            f"Genre: {movie['genre']}\n"
            f"Director: {movie['director']}\n"
            f"Cast: {', '.join(movie['actors'])}\n"
            f"Description: {movie['description']}"
        )
        metadata = {
            "title":    movie["title"],
            "year":     movie["year"],
            "genre":    movie["genre"],
            "director": movie["director"],
        }
        docs.append(Document(page_content=content, metadata=metadata))
    return docs

def create_vector_store() -> FAISS:
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    docs = build_documents()
    print(f"  Embedding {len(docs)} movie documents ...")
    vs = FAISS.from_documents(docs, embeddings)
    print("  [OK] FAISS vector store built.")
    return vs


_vector_store: Optional[FAISS] = None
def get_vector_store() -> "FAISS":
    global _vector_store
    if _vector_store is None:
        _vector_store = create_vector_store()
    return _vector_store



def similarity_search(query: str, k: int = 4) -> List[Document]:
    vs = get_vector_store()
    return vs.similarity_search(query, k=k)


# ─────────────────────────────────────────────────────────────────────────────────────────
# SECTION 5: Main Entry Point (runs when you execute: python vector_store.py)
# ─────────────────────────────────────────────────────────────────────────────────────────
# Useful for testing the vector store in isolation

if __name__ == "__main__":
    print("Building vector store ...")
    # Create and cache the vector store
    vs = create_vector_store()

    # Test queries to demonstrate semantic search
    test_queries = [
        "space exploration and simulated reality",
        "romantic love story and disaster",
        "crime corruption and moral dilemmas",
    ]

    print()
    
    # Run each test query and show the top 3 results
    for q in test_queries:
        print(f"Query: '{q}'")
        
        # Perform semantic similarity search for top 3 matches
        results = vs.similarity_search(q, k=3)
        
        # Display the top matches with their metadata
        for r in results:
            # Extract metadata and display in a readable format
            print(f"  -> {r.metadata['title']} ({r.metadata['year']}) [{r.metadata['genre']}]")
        print()