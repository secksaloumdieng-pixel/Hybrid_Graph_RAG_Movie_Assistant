
from __future__ import annotations
from typing import Optional, List, Dict
from neo4j import GraphDatabase
import config  
from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
import re


_driver = None
def get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    return _driver


def run_query(cypher: str, params: Optional[Dict] = None) -> List[Dict]:
    with get_driver().session() as session:
        result = session.run(cypher, params or {})
        return result.data()


# ─────────────────────────────────────────────────────────────────────────────────────────
# SECTION 2: Cypher Query Functions
# ─────────────────────────────────────────────────────────────────────────────────────────
# Pre-built queries for common questions about movies, actors, and directors

def get_actors_in_movie(movie_title: str) -> str:
    rows = run_query(
        """
        MATCH (p:Person)-[:ACTED_IN]->(m:Movie)
        WHERE toLower(m.title) CONTAINS toLower($title)
        RETURN m.title AS movie, collect(p.name) AS actors
        ORDER BY m.title
        """,
        {"title": movie_title},
    )
    
    # If no movies found, return a helpful error message
    if not rows:
        return f"No actors found for a movie matching '{movie_title}'."
    
    # Format the results as a readable string
    # For each movie returned, format as "Movie: X\nActors: Y, Z, ..."
    return "\n\n".join(
        f"Movie: {r['movie']}\nActors: {', '.join(r['actors'])}" for r in rows
    )


def get_movies_by_actor(actor_name: str) -> str:
    rows = run_query(
        """
        MATCH (p:Person)-[:ACTED_IN]->(m:Movie)
        WHERE toLower(p.name) CONTAINS toLower($name)
        RETURN p.name AS actor,
               collect(m.title + ' (' + toString(m.year) + ')') AS movies
        """,
        {"name": actor_name},
    )
    
    # If no actor found, return error message
    if not rows:
        return f"No movies found for actor matching '{actor_name}'."
    
    # Format results
    return "\n\n".join(
        f"Actor: {r['actor']}\nMovies: {', '.join(r['movies'])}" for r in rows
    )


def get_director_of_movie(movie_title: str) -> str:
    rows = run_query(
        """
        MATCH (d:Person)-[:DIRECTED]->(m:Movie)
        WHERE toLower(m.title) CONTAINS toLower($title)
        RETURN m.title AS movie, d.name AS director
        ORDER BY m.title
        """,
        {"title": movie_title},
    )
    
    if not rows:
        return f"No director found for movie matching '{movie_title}'."
    
    return "\n\n".join(
        f"Movie: {r['movie']}\nDirector: {r['director']}" for r in rows
    )


def get_movies_by_director(director_name: str) -> str:
    rows = run_query(
        """
        MATCH (d:Person)-[:DIRECTED]->(m:Movie)
        WHERE toLower(d.name) CONTAINS toLower($name)
        RETURN d.name AS director,
               collect(m.title + ' (' + toString(m.year) + ')') AS movies
        """,
        {"name": director_name},
    )
    
    if not rows:
        return f"No movies found for director matching '{director_name}'."
    
    return "\n\n".join(
        f"Director: {r['director']}\nMovies: {', '.join(r['movies'])}" for r in rows
    )


def get_co_actors(actor_name: str) -> str:
    rows = run_query(
        """
        MATCH (a:Person)-[:ACTED_IN]->(m:Movie)<-[:ACTED_IN]-(co:Person)
        WHERE toLower(a.name) CONTAINS toLower($name)
          AND a.name <> co.name
        RETURN a.name AS actor, collect(DISTINCT co.name) AS co_actors
        """,
        {"name": actor_name},
    )
    
    if not rows:
        return f"No co-actors found for '{actor_name}'."
    
    return "\n\n".join(
        f"Actor: {r['actor']}\nCo-actors: {', '.join(r['co_actors'])}" for r in rows
    )


def get_directors_of_actor(actor_name: str) -> str:

    rows = run_query(
        """
        MATCH (a:Person)-[:ACTED_IN]->(m:Movie)<-[:DIRECTED]-(d:Person)
        WHERE toLower(a.name) CONTAINS toLower($name)
        RETURN a.name AS actor,
               collect(DISTINCT d.name + ' (in ' + m.title + ')') AS directors
        """,
        {"name": actor_name},
    )
    
    if not rows:
        return f"No directors found for actor '{actor_name}'."
    
    return "\n\n".join(
        f"Actor: {r['actor']}\nDirectors: {', '.join(r['directors'])}" for r in rows
    )


def get_all_movies() -> str:
    """
    PURPOSE:
      Return a formatted list of all movies in the graph.
      Used as a fallback when no specific query matches.
    
    EXAMPLE OUTPUT:
      The Matrix (1999) — Sci-Fi
      Forrest Gump (1994) — Drama
      ...
    """
    rows = run_query(
        "MATCH (m:Movie) RETURN m.title AS title, m.year AS year, m.genre AS genre "
        "ORDER BY m.year"
    )
    
    if not rows:
        return "No movies found in the graph."
    
    return "\n".join(f"{r['title']} ({r['year']}) — {r['genre']}" for r in rows)


# ─────────────────────────────────────────────────────────────────────────────────────────
# SECTION 3: Known Entities Lists
# ─────────────────────────────────────────────────────────────────────────────────────────
# Lists of known actors, movies, and directors for entity extraction from user queries

# All known actors in our dataset
KNOWN_ACTORS = [
    "Keanu Reeves", "Tom Hanks", "Denzel Washington", "Leonardo DiCaprio",
    "Christian Bale", "Laurence Fishburne", "Carrie-Anne Moss", "Hugo Weaving",
    "Robin Wright", "Gary Sinise", "Helen Hunt", "Sandra Bullock", "Dennis Hopper",
    "Michael Nyqvist", "Jason Robards", "Ethan Hawke", "Heath Ledger",
    "Aaron Eckhart", "Joseph Gordon-Levitt", "Elliot Page", "Kate Winslet",
    "Catherine Zeta-Jones", "Matt Damon", "Mykelti Williamson",
]

# All known movies in our dataset
KNOWN_MOVIES = [
    "The Matrix", "Forrest Gump", "Cast Away", "Speed", "John Wick",
    "Philadelphia", "Training Day", "The Dark Knight", "Inception", "Titanic",
    "The Terminal", "Saving Private Ryan",
]

# All known directors in our dataset
KNOWN_DIRECTORS = [
    "Lana Wachowski", "Robert Zemeckis", "Jan de Bont", "Chad Stahelski",
    "Jonathan Demme", "Antoine Fuqua", "Christopher Nolan", "James Cameron",
    "Steven Spielberg",
]


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)  # retire ? , ! ...
    words = [word for word in text.split() if word not in {"the", "a", "an"}]
    return " ".join(words)


def _find_entity(query: str, entity_list: List[str]) -> Optional[str]:
    normalized_query = _normalize(query)

    for entity in entity_list:
        normalized_entity = _normalize(entity)

        if normalized_entity in normalized_query:
            return entity

    return None


# ─────────────────────────────────────────────────────────────────────────────────────────
# SECTION 4: Main Dispatcher / Query Router
# ─────────────────────────────────────────────────────────────────────────────────────────
# Analyzes natural language and routes to the appropriate Cypher function

def graph_retrieve(query: str) -> str:
    # Convert query to lowercase for easier keyword matching
    q = query.lower()

    # ─────────────────────────────────────────────────────────────────────────────
    # Intent Detection: Look for keyword signals
    # ─────────────────────────────────────────────────────────────────────────────
    # Each of these checks for specific keywords that indicate the user's intent
    
    # Check if asking about co-actors (people who worked together)
    asks_co_actors = any(w in q for w in ["acted with", "worked with", "co-act",
                                          "who else", "same movie as", "co-star"])
    
    # Check if asking about directors
    asks_director_query = any(w in q for w in ["who directed", "director of", "directed", "direct", "director"])
    
    # Check if asking for a director's filmography (movies by/directed by a director)
    asks_movies_director = any(w in q for w in ["movies by", "films by", "directed by", "movies did", "films did"]) or (any(w in q for w in ["direct", "director", "directed"]) and _find_entity(query, KNOWN_DIRECTORS))
    
    # Check if asking for an actor's filmography
    asks_movies_actor = any(w in q for w in ["movies", "films", "appeared", "starred",
                                            "acted in", "filmography"])
    
    # Check if asking for movie cast
    asks_cast = any(w in q for w in ["cast", "who acted", "who starred",
                                     "who is in", "actors in"])

    # ─────────────────────────────────────────────────────────────────────────────
    # Route to the appropriate Cypher function based on intent
    # ─────────────────────────────────────────────────────────────────────────────
    # The order matters: check more specific conditions first

    # 1. Multi-hop: Find co-actors
    if asks_co_actors:
        actor = _find_entity(query, KNOWN_ACTORS)
        if actor:
            return get_co_actors(actor)

    # 2. Multi-hop: Find directors who worked with an actor
    if asks_director_query and not asks_movies_director:
        actor = _find_entity(query, KNOWN_ACTORS)
        if actor:
            return get_directors_of_actor(actor)

    # 3. Director's filmography
    if asks_movies_director:
        director = _find_entity(query, KNOWN_DIRECTORS)
        if director:
            return get_movies_by_director(director)

    # 4. Director of a specific movie
    if asks_director_query:
        movie = _find_entity(query, KNOWN_MOVIES)
        if movie:
            return get_director_of_movie(movie)
        director = _find_entity(query, KNOWN_DIRECTORS)
        if director:
            return get_movies_by_director(director)

    # 5. Actor's filmography
    if asks_movies_actor:
        actor = _find_entity(query, KNOWN_ACTORS)
        if actor:
            return get_movies_by_actor(actor)

    # 6. Cast of a movie
    if asks_cast:
        movie = _find_entity(query, KNOWN_MOVIES)
        if movie:
            return get_actors_in_movie(movie)

    # 7. Generic actor lookup
    actor = _find_entity(query, KNOWN_ACTORS)
    if actor:
        return get_movies_by_actor(actor)

    # 8. Generic movie lookup
    movie = _find_entity(query, KNOWN_MOVIES)
    if movie:
        return get_actors_in_movie(movie)

    # 9. Fallback — list all movies
    return "Available movies in the graph:\n" + get_all_movies()


# ─────────────────────────────────────────────────────────────────────────────────────────
# SECTION 5: Main Entry Point (runs when you execute: python graph_retriever.py)
# ─────────────────────────────────────────────────────────────────────────────────────────
# Smoke test to verify graph retriever works

if __name__ == "__main__":
    # Test queries covering different types of questions
    tests = [
        "Who acted in The Matrix?",
        "What movies has Tom Hanks appeared in?",
        "Who directed Inception?",
        "Who has Keanu Reeves acted with?",
        "What movies did Christopher Nolan direct?",
        "Which directors has Denzel Washington worked with?",
    ]

    print("Graph retriever smoke test\n" + "=" * 50)
    
    # Run each test query
    for q in tests:
        print(f"\nQ: {q}")
        # Execute the query and print results
        print(graph_retrieve(q))