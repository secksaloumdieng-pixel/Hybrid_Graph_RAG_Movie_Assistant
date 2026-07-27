# Hybrid Graph RAG – Movie Assistant

A hybrid Retrieval-Augmented Generation (RAG) system that combines a **Neo4j knowledge graph** with **FAISS vector search**.

The application answers movie-related questions by automatically selecting the most suitable retrieval strategy:

- **Graph retrieval** for factual and relational questions.
- **Vector retrieval** for semantic search and recommendations.

For example, the system can answer both:

```text
Who acted in The Matrix?
Recommend a romantic movie to watch.
```

---

## Architecture Overview

```text
User query
    |
    v
Query Router
    |
    +-----------------------+
    |                       |
    v                       v
Graph Retriever         Vector Retriever
Neo4j + Cypher          FAISS + Embeddings
    |                       |
    +----------+------------+
               |
               v
        OpenAI LLM Chain
               |
               v
         Final Answer
```

---

## Query Routing

| Query type | Example | Retriever | Technology |
|---|---|---|---|
| Factual | `Who acted in The Matrix?` | Graph | Neo4j + Cypher |
| Relational | `Who has Tom Hanks worked with?` | Graph | Multi-hop graph traversal |
| Recommendation | `Recommend a sci-fi movie.` | Vector | FAISS similarity search |
| Semantic | `Find a movie about survival.` | Vector | OpenAI embeddings + FAISS |

The router first uses keyword-based rules. If it cannot determine the appropriate retriever, it asks `gpt-4o-mini` to classify the query.

---

## Quick Start

### Prerequisites

- Python 3.9 or later
- A Neo4j database, local or cloud-based
- An OpenAI API key

### Installation

```bash
git clone <your-repository-url>
cd Knowledge_Graph_RAG

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file at the root of the project:

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
OPENAI_API_KEY=your_openai_api_key
```

> Never commit the `.env` file because it contains private credentials.

### Load the Movie Dataset

Make sure Neo4j is running, then execute:

```bash
python3 main.py --load
```

This command clears the existing Neo4j data and loads the movie dataset.

---

## Usage

### Interactive Mode

```bash
python3 main.py
```

Example questions:

```text
Who acted in The Matrix?
What movies did Tom Hanks appear in?
Who directed Inception?
Who has Keanu Reeves acted with?
Recommend a sci-fi movie.
Find me something romantic to watch.
```

Available commands:

```text
help
quit
exit
q
```

### Demo Mode

```bash
python3 main.py --demo
```

Runs five predefined questions demonstrating both retrieval strategies.

### Evaluation Mode

```bash
python3 main.py --eval
```

Runs a benchmark with ten questions and reports:

- Routing accuracy
- Graph routing accuracy
- Vector routing accuracy
- Average hybrid-pipeline response time
- Incorrect routing decisions

---

## Project Structure

```text
Knowledge_Graph_RAG/
├── main.py               # Command-line entry point
├── config.py             # Environment configuration loader
├── router.py             # Query routing logic
├── rag_chain.py          # Hybrid RAG pipeline
├── graph_loader.py       # Neo4j dataset loader
├── graph_retriever.py    # Cypher graph retrieval
├── vector_store.py       # FAISS vector retrieval
├── evaluate.py           # Routing benchmark suite
├── requirements.txt      # Python dependencies
├── .env                  # Local credentials
├── .gitignore            # Git exclusions
└── README.md             # Project documentation
```

---

## Technologies

- Python
- OpenAI API
- LangChain
- Neo4j
- Cypher
- FAISS
- python-dotenv

---

## Limitations

This is an educational project using a small dataset of 12 movies.

Entity matching currently relies on a known list of titles, actors, and directors. For example, the system may recognize `The Matrix` but not necessarily `Matrix` alone. This can be improved with query normalization or fuzzy matching.

---

## License

This project is intended for educational purposes.