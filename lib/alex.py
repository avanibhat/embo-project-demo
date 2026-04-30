from pyalex import Works, Authors, config
import pyalex
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from lib.config import EMAIL
from lib import setup_logging

# Setup logger for this module
logger = setup_logging(__name__)


config.email = EMAIL
config.max_retries = 3
config.retry_backoff_factor = 0.1
config.retry_http_codes = [429, 500, 503]


@dataclass
class OpenAlexAuthor:
    """Represents an author with their OpenAlex information."""
    display_name: str
    openalex_author_id: str
    orcid: Optional[str] = None
    display_name_alternatives: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert the author to a dictionary."""
        return {
            'display_name': self.display_name,
            'openalex_author_id': self.openalex_author_id,
            'orcid': self.orcid,
            'display_name_alternatives': self.display_name_alternatives
        }

@dataclass
class Publication:
    """Represents a publication with all its metadata."""
    title: str
    authors: List[OpenAlexAuthor]
    publication_date: Optional[str] = None
    journal: Optional[str] = None
    doi: Optional[str] = None
    pmid: Optional[str] = None
    openalex_id: Optional[str] = None
    cited_by_count: int = 0
    type: Optional[str] = None
    abstract: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert the publication to a dictionary."""
        return {
            'title': self.title,
            'authors': [author.to_dict() for author in self.authors],
            'publication_date': self.publication_date,
            'journal': self.journal,
            'doi': self.doi,
            'pmid': self.pmid,
            'openalex_id': self.openalex_id,
            'cited_by_count': self.cited_by_count,
            'type': self.type,
            'abstract': self.abstract
        }

    @classmethod
    def from_work(cls, work: pyalex.Work) -> 'Publication':
        """Create a Publication from an OpenAlex Work object."""
        authors = []
        for authorship in work.get('authorships', []):
            # Handle case where author might be None
            author = authorship.get('author') or {}
            author_id = author.get('id', '') or ''
            
            # Fetch author details from OpenAlex
            # Note: Some author IDs in OpenAlex return 404 errors,
            # so we need to handle failures gracefully
            try:
                if author_id:
                    open_alex_author = Authors()[author_id]
                else:
                    open_alex_author = None
            except Exception as e:
                # Log but don't fail - continue processing publication
                # even if some author details are unavailable
                logger.warning(
                    f"Could not fetch author details for "
                    f"{author_id}: {e}"
                )
                open_alex_author = None
            
            # Handle case where Authors() returns None
            if open_alex_author is None:
                open_alex_author = {}
            
            authors.append(OpenAlexAuthor(
                display_name=open_alex_author.get('display_name', ''),
                display_name_alternatives=open_alex_author.get(
                    'display_name_alternatives', []
                ),
                # Store the full OpenAlex author ID URL
                openalex_author_id=author_id,
                orcid=author.get('orcid', '')  # ORCID if available
            ))
        
        # Handle case where primary_location or source might be None
        primary_location = work.get('primary_location') or {}
        source = primary_location.get('source') or {}
        journal = source.get('display_name', '')
        
        # Get PMID if available - handle case where ids might be None
        ids = work.get('ids') or {}
        pmid = ids.get('pmid', '')

        return cls(
            title=work.get('title', ''),
            authors=authors,
            publication_date=work.get('publication_date'),
            journal=journal,
            doi=work.get('doi'),
            pmid=pmid,
            openalex_id=work.get('id'),
            cited_by_count=work.get('cited_by_count', 0),
            type=work.get('type'),
            abstract=work.get('abstract')
        )


class OpenAlexSearch:
    """
    A simple class for searching academic papers using OpenAlex API via pyalex.
    """
    
    def __init__(self):
        """Initialize the OpenAlex search client."""
        # Note: We don't store Works() or Authors() instances as they maintain
        # internal state that can cause issues when reused. Instead, we create
        # fresh instances in each method.
        pass
    
    def search_by_title(
        self, title: str, limit: int = 10
    ) -> Optional[List[Publication]]:
        """
        Search for papers by title.
        
        Args:
            title (str): The title or partial title to search for
            limit (int): Maximum number of results to return (default: 10)
            
        Returns:
            List[Publication]: List of Publication objects with metadata
        """
        try:
            # IMPORTANT: remove commas from the title, otherwise the search will fail
            # commas are interpreted as parameter separators
            title = title.replace(',', '')
            # Search for works with the given title using a fresh Works instance
            search_results = Works().search_filter(title=title)
            if search_results is not None:
                returned_works = search_results.get()
                if returned_works is None:
                    returned_works = []
            else:
                returned_works = []
            # Extract relevant information from each result
            papers = []
            for work in returned_works[:limit]:
                paper = Publication.from_work(work)
                papers.append(paper)
            return papers
        
        except Exception as e:
            logger.error(f"Error searching for papers by title: {e}")
            return None
    
    def search_by_doi(self, doi: str) -> Optional[Publication]:
        """
        Search for a paper by its DOI.
        
        Args:
            doi (str): The DOI of the paper (e.g., "10.7717/peerj.4375")
            
        Returns:
            Optional[Publication]: Paper information or None if not found
        """
        if not doi:
            return None
        
        try:
            # Construct the full DOI URL if not already provided
            if not doi.startswith('https://doi.org/'):
                doi_url = f"https://doi.org/{doi}"
            else:
                doi_url = doi
            
            # Get the work by DOI using a fresh Works instance
            try:
                work = Works()[doi_url]
                return Publication.from_work(work)
            except Exception as e:
                logger.warning(f"No paper found for DOI {doi}: {e}")
                return None
        except Exception as e:
            logger.error(f"Error searching for paper by DOI {doi}: {e}")
            return None
        
    def search_by_author_name(self, last_name: str, first_name: str) -> List[OpenAlexAuthor]:
        """
        Search for authors by name.
        """
        query = f"{last_name} {first_name}"
        # Use a fresh Authors instance to avoid state issues
        search_results = Authors().search(query)
        if search_results is not None:
            returned_authors = search_results.get()
        else:
            returned_authors = []
        authors = [OpenAlexAuthor(
            display_name=author.get('display_name', ''),
            display_name_alternatives=author.get('display_name_alternatives', []),
            openalex_author_id=author.get('id', ''),
            orcid=author.get('orcid', '')
        ) for author in returned_authors]
        return authors
    
    def search_by_author_id(self, author_id: str, limit: Optional[int] = None) -> List[Publication]:
        """
        Search for publications by author ID.
        
        Args:
            author_id: The OpenAlex author ID (e.g., "https://openalex.org/A1234567890")
            limit: Maximum number of results to return. If None, returns all results.
        
        Returns:
            List[Publication]: List of publications by the author
        """
        # Create a fresh Works instance to avoid state issues
        works = Works().filter(author={"id": author_id})
        if works is not None:
            # Use paginate() to get all results if no limit is specified
            if limit is None:
                returned_works = []
                for page in works.paginate(per_page=200):
                    returned_works.extend(page)
            else:
                returned_works = works.get()[:limit]
        else:
            returned_works = []
        publications = [Publication.from_work(work) for work in returned_works]
        return publications
