import requests
import re
from typing import List, Dict
from lib.api_tools import PubMed
from lib import GOOGLE_API_KEY, GOOGLE_CX, setup_logging

logger = setup_logging(__name__)


class GoogleSearcher:
    """Simple Google search using Custom Search API. The custom search must be
    configured to search pubmed.ncbi.nlm.nih.gov/* plust the entire web
    This is set up in https://programmablesearchengine.google.com/controlpanel/all"""
    
    def __init__(self):
        # this was set up
        self.api_key = GOOGLE_API_KEY
        self.cx = GOOGLE_CX
        self.base_url = "https://www.googleapis.com/customsearch/v1"
        
        if not self.api_key or not self.cx:
            raise ValueError(
                "GOOGLE_API_KEY and GOOGLE_CX must be set in "
                "environment variables"
            )
    
    def search_paper(self, title: str, num_results: int = 1) -> List[Dict]:
        """
        Search for a paper by title and return top results
        
        Args:
            title: The paper title to search for
            num_results: Number of results to return (max 10)
            
        Returns:
            List of dictionaries containing search results
        """
        params = {
            'key': self.api_key,
            'cx': self.cx,
            'q': title,
            'num': min(num_results, num_results)  # API limit is 10 per request
        }
        
        try:
            logger.info(f"Searching for paper: '{title}'")
            response = requests.get(self.base_url, params=params)
            response.raise_for_status()
            
            data = response.json()
            items = data.get('items', [])
            
            results = []
            for i, item in enumerate(items):
                result = {
                    'rank': i + 1,
                    'title': item.get('title', ''),
                    'link': item.get('link', ''),
                    'snippet': item.get('snippet', ''),
                    'display_link': item.get('displayLink', '')
                }
                results.append(result)
                logger.info(f"Result {i+1}: {result['title'][:50]}...\t{result['link']}")
            
            logger.info(f"Found {len(results)} results'")
            return results
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Request failed for '{title}': {e}")
            return []
        except Exception as e:
            logger.error(f"Unexpected error searching for '{title}': {e}")
            return []

    def google_powered_pubmed_search_by_tittle(self, title, num_results: int = 1) -> str:
        """
        Adds Google-powered PubMed search data to the supplied publication data. The title is used to retrieve
        the pubmed link. The pubmed links is used to retrieve the DOI.
        """
        pubmed_doi = ""
        
        # Google search
        try:
            google_results = self.search_paper(title, num_results)
        except Exception as e:
            logger.error(f"Error in Google search for '{title[:20]}': {e}")
            return pubmed_doi
        
        if not google_results:
            logger.warning(f"No Google-powered PubMed results found for '{title}'")
            return pubmed_doi
        
        # Scan results to find the first PubMed or PMC link
        pubmed_result = next((result for result in google_results if re.match(
            r'https://(pubmed|pmc)\.ncbi\.nlm\.nih\.gov/', result['link'])
        ), None)
        
        if not pubmed_result:
            logger.warning(f"No PubMed/PMC link found in Google results for '{title}'")
            return pubmed_doi
        
        pubmed_link = pubmed_result['link']
        
        # Extract PubMed ID (PMID) or PMC ID (PMCID)
        pmid_match = re.search(r'pubmed\.ncbi\.nlm\.nih\.gov/(\d+)', pubmed_link)
        pmcid_match = re.search(r'pmc\.ncbi\.nlm\.nih\.gov/articles/(PMC\d+)', pubmed_link)
        
        if pmid_match:
            article_id = pmid_match.group(1)
            query = f"{article_id}[PMID]"
        elif pmcid_match:
            article_id = pmcid_match.group(1)
            query = f"{article_id}[PMC]"
        else:
            logger.warning(f"Neither PMID nor PMCID could be extracted from '{pubmed_link}'")
            return pubmed_doi
        
        # Step 4: PubMed query using custom PubMed module
        try:
            pubmed = PubMed()
            articles = pubmed.search(query, limit=1)

            if articles:
                pubmed_doi = articles[0].doi
                logger.info(f"Identified DOI: {pubmed_doi} for {pubmed_link}")
            else:
                logger.warning(f"No articles found in PubMed for ID '{article_id}'")
        except Exception as e:
            logger.error(f"Error in PubMed query for '{pubmed_link}': {e}")

        return pubmed_doi
