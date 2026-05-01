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
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            self.driver.verify_connectivity()
            logger.info("Successfully connected to Neo4j Knowledge Graph.")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")

    def close(self):
        """Safely close the database connection."""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j connection closed.")

    # --- Skeleton Graph Methods ---

    def create_document_node(self, doc_id: str, title: str):
        """Example: Create the root node for an uploaded PDF."""
        query = """
        MERGE (d:Document {id: $doc_id})
        SET d.title = $title
        RETURN d
        """
        with self.driver.session() as session:
            session.run(query, doc_id=doc_id, title=title)

    def create_concept_relationship(self, doc_id: str, concept_name: str, definition: str):
        """Example: Link a Document to an extracted Concept."""
        query = """
        MATCH (d:Document {id: $doc_id})
        MERGE (c:Concept {name: $concept_name})
        SET c.definition = $definition
        MERGE (d)-[:CONTAINS]->(c)
        RETURN c
        """
        with self.driver.session() as session:
            session.run(query, doc_id=doc_id, concept_name=concept_name, definition=definition)
            
# Instantiate a single global client to be used across the app
graph_db = Neo4jClient()