from typing import List, Dict, Any, Optional
import pandas as pd
from openai import OpenAI
import json
from tenacity import retry, stop_after_attempt, wait_exponential
from lib import OPENAI_API_KEY, setup_logging
from lib.config import (
    OPENAI_MODEL_NAME,
    PUBLICATION_PARSING_PROMPT_TEMPLATE,
    PUBLICATION_PARSING_RESPONSE_FORMAT,
    WEB_SEARCH_PROMPT_TEMPLATE,
    WEB_SEARCH_RESPONSE_FORMAT
)

# Module-level logger
logger = setup_logging(__name__)


class SimpleAIParser:
    """Enhanced AI parser with OpenAlex autocomplete for Excel publication data"""

    def __init__(self):
        self.openai_client = OpenAI(api_key=OPENAI_API_KEY)
        self.response_format = PUBLICATION_PARSING_RESPONSE_FORMAT

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        reraise=True
    )
    def _call_ai_api_and_parse(self, prompt: str) -> Dict[str, Any]:
        """Call the OpenAI API and parse the response with retry logic.
        
        Args:
            prompt: The formatted prompt to send to the AI
            
        Returns:
            Parsed data as a dictionary
            
        Raises:
            Exception: If the API call or parsing fails after all retries
        """
        try:
            # Call the API
            response = self.openai_client.responses.create(
                model=OPENAI_MODEL_NAME,
                input=[
                    {
                        "role": "system",
                        "content": ("You are a rigorous pedantic scientific publication parser. "
                                    "Parse the given publication list and return "
                                    "the results as JSON.")
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                text=self.response_format,
                metadata={"task": "publication_parsing"}
            )
            
            # Parse the response
            return json.loads(response.output_text)
            
        except Exception as e:
            logger.warning(
                f"API call or parsing failed (will retry): {str(e)}"
            )
            raise e

    def parse_publications_with_ai(
        self, raw_publications: str, row_id: Optional[Any] = None
    ) -> List[Dict[str, Any]]:
        """Use AI to parse raw publication text into structured data with retry logic.

        Args:
            raw_publications: Raw publication text to parse
            row_id: Optional row ID for error tracking and logging

        Returns:
            List of parsed publication dictionaries
        """

        if pd.isna(raw_publications) or not raw_publications.strip():
            return []

        prompt = PUBLICATION_PARSING_PROMPT_TEMPLATE.format(
            raw_publications=raw_publications
        )

        try:
            parsed_data = self._call_ai_api_and_parse(prompt)

            # DEBUG: Show AI parsing results
            logger.debug(f"   Parsed {len(parsed_data['publications'])} publications")

            # Convert to list of dicts for compatibility
            publications = []
            for i, pub in enumerate(parsed_data['publications'], 1):
                # Split semicolon-separated authors
                authors = [author.strip() for author in pub['authors'].split(';') if author.strip()]

                pub_dict = {
                    'original_row_id': row_id,
                    'title': pub['title'],
                    'authors': authors,
                    'year': pub.get('year'),
                    'journal': pub.get('journal'),
                    'doi': pub.get('doi'),
                    'raw_text': pub['raw_text']
                }
                publications.append(pub_dict)

                # DEBUG: Show each parsed publication
                logger.debug(f"   📄 Publication {i}: {json.dumps(pub_dict, indent=2)}")

            logger.debug(f"AI parsed {len(publications)} publications")
            return publications

        except Exception as e:
            logger.error(
                f"Failed to parse publications (row_id: {row_id}): {str(e)}"
            )
            return []


class SimpleAgenticSearch:
    """Simple agentic web search tool using OpenAI's web search API"""

    def __init__(self):
        self.openai_client = OpenAI(api_key=OPENAI_API_KEY)

    def search_article_by_title(self, title: str) -> Dict[str, Any]:
        """Search the web for a scientific article by its title.
        
        Args:
            title: The title of the article to search for
            
        Returns:
            Dictionary containing title, journal, and DOI of the article
        """
        try:
            prompt = WEB_SEARCH_PROMPT_TEMPLATE.format(title=title)
            
            response = self.openai_client.responses.create(
                model=OPENAI_MODEL_NAME,
                input=[
                    {
                        "role": "system",
                        "content": "You are a web search assistant specialized in finding scientific articles."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                text=WEB_SEARCH_RESPONSE_FORMAT,
                tools=[{"type": "web_search"}],
                metadata={"task": "web_search_article"}
            )
            
            # Parse the response
            logger.debug(f"Raw response output_text: {response.output_text}")
            result = json.loads(response.output_text)
            logger.debug(f"Web search result for '{title}': {result}")
            if result.get('doi', ''):
                logger.info(f"Agentic Web search found DOI: {result.get('doi', '')}")
            else:
                logger.info(f"Agentic Web search did not find a DOI for '{title}'")
            return result
            
        except Exception as e:
            logger.error(f"Web search failed for title '{title}': {str(e)}")
            logger.error(f"Exception type: {type(e)}")
            logger.error(f"Exception details: {e}")
            return {"title": None, "journal": None, "doi": None}
