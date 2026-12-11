from neo4j import GraphDatabase
from app.core.config import settings

class Neo4jService:
    def __init__(self):
        self._driver = None

    def connect(self):
        if not self._driver:
            self._driver = GraphDatabase.driver(
                settings.NEO4J_URI,
                auth=(settings.NEO4J_USERNAME, settings.NEO4J_PASSWORD)
            )

    def close(self):
        if self._driver:
            self._driver.close()

    def execute_query(self, query: str, parameters: dict = None):
        self.connect()
        with self._driver.session() as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]

neo4j_service = Neo4jService()