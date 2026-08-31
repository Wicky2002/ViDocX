import os
import logging

try:
    from neo4j import GraphDatabase, basic_auth
except ImportError:
    logger = logging.getLogger(__name__)
    logger.warning("neo4j package not installed. Install it with: pip install neo4j")
    GraphDatabase = None
    basic_auth = None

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
            # neo4j driver 6.x rejects a plain (user, password) tuple for
            # `auth` -- fails with an opaque "unauthorized" error even
            # against a server that accepts the exact same credentials via
            # cypher-shell (confirmed live: this is a driver-side auth
            # object issue, not a wrong password). basic_auth() is what
            # the driver actually expects.
            driver = GraphDatabase.driver(self.uri, auth=basic_auth(self.user, self.password))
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

    def create_concept_relates_to(self, doc_id: str, from_concept: str, to_concept: str):
        """
        Records a genuine concept-to-concept connection, not just
        "co-occurs somewhere in the same document" -- called when a body
        paragraph under `from_concept`'s section is classified by
        classify_frame() as related_concept to `to_concept` (i.e. there's
        real textual evidence the two are connected, the same signal
        already used to narrate "related to X, introduced earlier").

        This is the fix for "I didn't see the connections" -- until now,
        Concept nodes only ever connected to their Document (a star
        topology per document, equivalent to a flat list), never to each
        other. No-op if not connected, if the concepts are identical (a
        section can't be "related to" itself), or if either concept name
        is empty.
        """
        if not self.driver or not from_concept or not to_concept or from_concept == to_concept:
            return
        query = """
        MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(a:Concept {name: $from_concept})
        MATCH (d)-[:CONTAINS]->(b:Concept {name: $to_concept})
        MERGE (a)-[:RELATES_TO]-(b)
        """
        try:
            with self.driver.session() as session:
                session.run(query, doc_id=doc_id, from_concept=from_concept, to_concept=to_concept)
        except Exception as e:
            logger.warning(f"create_concept_relates_to failed, continuing without graph writes: {e}")

    def get_concept_neighborhood(self, doc_id: str, concept_name: str) -> list:
        """
        Returns every concept directly connected to `concept_name` via a
        real RELATES_TO edge (not just "also in this document") --
        structured facts about what the graph actually knows is connected
        to this concept, for injecting into a generation prompt alongside
        retrieved text (see Aug 8's Q&A/explanation prompt wiring) and for
        a graph-based grounding check (Aug 10) that verifies a claimed
        relationship actually exists as an edge, not just plausible text.

        Both matches require the same Document's CONTAINS edge -- Concept
        nodes are MERGEd globally by name (see create_concept_relationship),
        so without this, a common header name (e.g. "Introduction") shared
        by a different, unrelated document could leak in as a false
        neighbor. Returns [] if not connected or the concept has no
        recorded relationships yet -- callers must treat that as "no graph
        context available", not an error, same convention as
        get_document_concepts.
        """
        if not self.driver or not concept_name:
            return []
        query = """
        MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c:Concept {name: $concept_name})
        MATCH (c)-[:RELATES_TO]-(neighbor:Concept)<-[:CONTAINS]-(d)
        RETURN DISTINCT neighbor.name AS name, neighbor.definition AS definition
        """
        try:
            with self.driver.session() as session:
                result = session.run(query, doc_id=doc_id, concept_name=concept_name)
                return [{"name": r["name"], "definition": r["definition"] or ""} for r in result]
        except Exception as e:
            logger.warning(f"get_concept_neighborhood failed, continuing without graph context: {e}")
            return []

    def get_concept_history(self, doc_id: str, concept_name: str) -> list:
        """
        Persistent cross-document concept graph (Aug 31 backup item):
        which OTHER documents (if any) already introduced this exact
        concept name, before this one. Concept nodes are already MERGEd
        globally by name (see create_concept_relationship) -- Neo4j has
        been holding this cross-document connection since Week 2, it has
        simply never been queried or surfaced anywhere until now. Every
        other graph read in this module deliberately SCOPES to the
        current document (get_concept_neighborhood, get_document_concepts)
        specifically to avoid a same-named-but-unrelated concept from a
        different document leaking in as a false relationship; this
        query is the one deliberate exception, since "you've seen this
        concept before, in another document" is the whole point here,
        not a bug to guard against.

        Returns [] if not connected, if the concept name is empty, or if
        no other document has ever introduced this concept -- callers
        must treat that as "no prior history", not an error, same
        convention as every other read in this module.
        """
        if not self.driver or not concept_name:
            return []
        query = """
        MATCH (other:Document)-[:CONTAINS]->(c:Concept {name: $concept_name})
        WHERE other.id <> $doc_id
        RETURN DISTINCT other.id AS doc_id, other.title AS title
        """
        try:
            with self.driver.session() as session:
                result = session.run(query, doc_id=doc_id, concept_name=concept_name)
                return [{"doc_id": r["doc_id"], "title": r["title"] or r["doc_id"]} for r in result]
        except Exception as e:
            logger.warning(f"get_concept_history failed, continuing without cross-document context: {e}")
            return []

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