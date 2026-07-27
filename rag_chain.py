# Import LangChain's LLM interface
from langchain_openai import ChatOpenAI

# Import LangChain's prompt templating system
from langchain_core.prompts import ChatPromptTemplate

# Import LangChain's output parser (converts LLM output to strings)
from langchain_core.output_parsers import StrOutputParser

# Import LangChain's Document class (for type hints)
from langchain_core.documents import Document

# Import configuration (ensures API keys are loaded)
import config  # noqa: F401

# Import the query router
from router import route

# Import the graph-based retriever
from graph_retriever import graph_retrieve

# Import the vector-based retriever
from vector_store import similarity_search

# ─────────────────────────────────────────────────────────────────────────────────────────
# SECTION 1: LLM Configuration & Prompt Template
# ─────────────────────────────────────────────────────────────────────────────────────────
_LLM = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

# Define the prompt template for answer generation
# This tells the LLM exactly how to generate answers
_ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """You are a knowledgeable movie assistant.

Use ONLY the context below to answer the user's question. If the context
does not contain enough information to answer confidently, say so explicitly
rather than guessing.

--- CONTEXT START ---
{context}
--- CONTEXT END ---

Question: {question}

Answer:"""
)

# The | operator chains components left to right
_chain = _ANSWER_PROMPT | _LLM | StrOutputParser()

# ─────────────────────────────────────────────────────────────────────────────────────────
# SECTION 2: Helper Functions
# ─────────────────────────────────────────────────────────────────────────────────────────

def _format_docs(docs: list[Document]) -> str:
    # Join all documents' page_content with a separator
    # "\n\n---\n\n" creates a clear visual break between documents
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


# ─────────────────────────────────────────────────────────────────────────────────────────
# SECTION 3: Main RAG Pipeline
# ─────────────────────────────────────────────────────────────────────────────────────────

def run_hybrid_rag(query: str, verbose: bool = True) -> dict:
  
    # ─────────────────────────────────────────────────────────────────────────────
    # PHASE 1: Route the query to determine which retriever to use
    # ─────────────────────────────────────────────────────────────────────────────
    # route() returns either "graph" or "vector"
    retriever_type = route(query)
    
    # If verbose mode is on, print which retriever was chosen
    if verbose:
        print(f"  [Router]  -> {retriever_type.upper()} retrieval")

    # ─────────────────────────────────────────────────────────────────────────────
    # PHASE 2: Retrieve context using the chosen retriever
    # ─────────────────────────────────────────────────────────────────────────────
    
    # Check which retriever type was chosen
    if retriever_type == "graph":
        # Use graph retriever (Neo4j Cypher queries)
        # graph_retrieve() returns a string with the query results
        context = graph_retrieve(query)
    else:
        # Use vector retriever (FAISS semantic search)
        # similarity_search() returns a list of LangChain Documents
        docs = similarity_search(query, k=4)
        # k=4 means return top 4 most similar movies
        
        # Convert the Documents to a single context string for the LLM
        context = _format_docs(docs)

    # If verbose mode is on, print how much context was retrieved
    if verbose:
        print(f"  [Context] {len(context)} chars retrieved")

    # ─────────────────────────────────────────────────────────────────────────────
    # PHASE 3: Generate the final answer using the LLM
    # ─────────────────────────────────────────────────────────────────────────────
    
    # Invoke the RAG chain to generate the answer
    # The chain does: prompt formatting → LLM call → string parsing
    # We pass two variables:
    #   - context: the retrieved information
    #   - question: the original user query
    answer = _chain.invoke({"context": context, "question": query})

    # ─────────────────────────────────────────────────────────────────────────────
    # PHASE 4: Return results in a structured dictionary
    # ─────────────────────────────────────────────────────────────────────────────
    
    # Package everything into a result dictionary
    return {
        "query":     query,                  # The original question
        "retriever": retriever_type,         # 'graph' or 'vector'
        "context":   context,                # Raw retrieved context
        "answer":    answer,                 # LLM-generated answer
    }


# ─────────────────────────────────────────────────────────────────────────────────────────
# SECTION 4: Main Entry Point (runs when you execute: python rag_chain.py)
# ─────────────────────────────────────────────────────────────────────────────────────────
# Quick demo of the hybrid RAG pipeline

if __name__ == "__main__":
    # Sample queries that showcase both retrieval paths
    sample_queries = [
        # GRAPH queries (structural)
        "Who acted in The Matrix?",
        
        # VECTOR queries (semantic/recommendation)
        "Recommend a movie about survival on a deserted island.",
        
        # GRAPH queries (multi-hop)
        "Who has Tom Hanks worked with across his films?",
        
        # VECTOR queries (mood/theme-based)
        "Find me something romantic and emotional to watch.",
        
        # GRAPH queries (director filmography)
        "What did Christopher Nolan direct?",
    ]

    print("Hybrid RAG Demo\n" + "=" * 60)
    
    # Run each query through the pipeline
    for q in sample_queries:
        print(f"\nQ: {q}")
        
        # Execute the full RAG pipeline
        result = run_hybrid_rag(q, verbose=True)
        
        # Print the final answer
        print(f"A: {result['answer']}")
        print("-" * 60)