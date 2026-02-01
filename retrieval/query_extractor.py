"""Extract entities from user queries using Claude."""

import json
import re
from typing import List, Dict

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


QUERY_ENTITY_PROMPT = """You are an expert at extracting entities from search queries.

Extract all named entities (people, organizations, locations, products, concepts) from the query below.
Return a JSON list of objects with "name" and "type" fields.

Entity Types:
- PERSON: Individual people (e.g., "Warren Buffett", "Charlie Munger")
- ORGANIZATION: Companies, institutions (e.g., "Berkshire Hathaway", "GEICO")
- LOCATION: Places, countries, cities (e.g., "Omaha", "United States")
- PRODUCT: Products, services (e.g., "insurance", "stock")
- CONCEPT: Abstract concepts, terms (e.g., "investment strategy", "float")

Guidelines:
- Extract ALL relevant entities, even if they seem general
- Include domain-specific terms as CONCEPT entities
- Normalize names (lowercase, consistent format)
- Return ONLY the JSON list, no explanation

Query: {query}

Return format:
[
  {{"name": "entity name", "type": "PERSON"}},
  {{"name": "another entity", "type": "ORGANIZATION"}}
]
"""


class QueryEntityExtractor:
    """Extract entities from queries using Claude API."""

    def __init__(self, model: str = "claude-sonnet-4-20250514", api_key: str = None):
        """Initialize the extractor with Claude model.

        Args:
            model: Claude model name
            api_key: Anthropic API key
        """
        self.model = model
        prompt = ChatPromptTemplate.from_template(QUERY_ENTITY_PROMPT)
        llm = ChatAnthropic(
            model=model,
            temperature=0.0,
            anthropic_api_key=api_key
        )
        self.chain = prompt | llm | StrOutputParser()

    def extract(self, query: str) -> List[Dict[str, str]]:
        """Extract entities from a query.

        Args:
            query: User query string

        Returns:
            List of entity dicts with 'name' and 'type' keys
        """
        try:
            response = self.chain.invoke({"query": query})

            # Clean markdown code blocks if present
            response = response.strip()
            if response.startswith("```"):
                # Remove opening ```json or ```
                response = re.sub(r'^```(?:json)?\s*\n', '', response)
                # Remove closing ```
                response = re.sub(r'\n```\s*$', '', response)
                response = response.strip()

            # Parse JSON
            entities = json.loads(response)

            # Normalize entity names to lowercase
            for entity in entities:
                entity["name"] = entity["name"].lower()

            return entities

        except json.JSONDecodeError as e:
            print(f"⚠️  Failed to parse entity extraction response: {e}")
            print(f"Response was: {response[:200]}")
            return []
        except Exception as e:
            print(f"⚠️  Entity extraction failed: {e}")
            return []
