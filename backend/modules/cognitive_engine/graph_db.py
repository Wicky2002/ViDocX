import os
import logging

try:
    from neo4j import GraphDatabase
except ImportError:
    logger = logging.getLogger(__name__)
    logger.warning("neo4j package not installed. Install it with: pip install neo4j")
    GraphDatabase = None

logger = logging.getLogger(__name__)

class Neo4jClient:
    def __init__(self):
        self.uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = os.getenv("NEO4J_USER", "neo4j")
        self.password = os.getenv("NEO4J_PASSWORD", "password")
        self.driver = None

    def connect(self):
        """Establish the connection to the Neo4j database."""
        if GraphDatabase is None:
            logger.error("neo4j package not installed -- cannot connect. Install it with: pip install neo4j")
            self.driver = None
            return

        try:
            driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            driver.verify_connectivity()
            self.driver = driver
            logger.info("Successfully connected to Neo4j Knowledge Graph.")
        except Exception as e:
            # IMPORTANT: leave self.driver as None on failure. Assigning it
            # before verify_connectivity() (as this used to do) left a
            # non-None-but-unreachable driver in place, so every
            # `if graph_db.driver:` check downstream thought it was
            # connected and paid a multi-second timeout on every call
            # instead of skipping the graph immediately.
            self.driver = None
            logger.error(f"Failed to connect to Neo4j: {e}")

    def close(self):
        """Safely close the database connection."""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j connection closed.")

    # --- Skeleton Graph Methods ---

    def create_document_node(self, doc_id: str, title: str):
        """Create the root node for an uploaded PDF. No-op if not connected."""
        if not self.driver:
            return
        query = """
        MERGE (d:Document {id: $doc_id})
        SET d.title = $title
        RETURN d
        """
        try:
            with self.driver.session() as session:
                session.run(query, doc_id=doc_id, title=title)
        except Exception as e:
            logger.warning(f"create_document_node failed, continuing without graph writes: {e}")

    def create_concept_relationship(self, doc_id: str, concept_name: str, definition: str):
        """Link a Document to an extracted Concept. No-op if not connected."""
        if not self.driver:
            return
        query = """
        MATCH (d:Document {id: $doc_id})
        MERGE (c:Concept {name: $concept_name})
        SET c.definition = $definition
        MERGE (d)-[:CONTAINS]->(c)
        RETURN c
        """
        try:
            with self.driver.session() as session:
                session.run(query, doc_id=doc_id, concept_name=concept_name, definition=definition)
        except Exception as e:
            logger.warning(f"create_concept_relationship failed, continuing without graph writes: {e}")

    def get_document_concepts(self, doc_id: str) -> list:
        """
        Fetch every concept already linked to a document, for the Cognitive
        Engine's Tier 1 template generator to match new figures/tables
        against. Returns [] if there's no connection or no concepts yet --
        callers must treat that as "no graph context available", not an
        error.
        """
        if not self.driver:
            return []
        query = """
        MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c:Concept)
        RETURN c.name AS name, c.definition AS definition
        """
        try:
            with self.driver.session() as session:
                result = session.run(query, doc_id=doc_id)
                return [{"name": r["name"], "definition": r["definition"] or ""} for r in result]
        except Exception as e:
            logger.warning(f"get_document_concepts failed, continuing without graph context: {e}")
            return []

# Instantiate a single global client to be used across the app
graph_db = Neo4jClient()