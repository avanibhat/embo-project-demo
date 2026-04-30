from dataclasses import dataclass, field, asdict, InitVar
from pathlib import Path
import json
import re
from typing import List, Dict, Any, Optional
from tenacity import retry, stop_after_attempt, wait_exponential
import requests
import time
from lxml.etree import fromstring, ParseError, _Element
from requests.exceptions import HTTPError
from lib import NCBI_API_KEY
import pandas as pd

from lib import setup_logging
logger = setup_logging(__name__)


# a function to extract the inner text from the JATS XML using itertext()
def innertext(el: _Element) -> str:
    """Extract the inner text from an XML element.
    Args:
        el: The XML element to extract the inner text from.
        encoding: The encoding to use to decode the inner text.
    Returns:
        The inner text of the XML element.
    """
    txt = ' '.join(el.itertext())
    # remove double spaces
    txt = re.sub(' +', ' ', txt)
    return txt


def stringify_doi(doi):
    """Convert DOI to a filesystem-safe string."""
    return doi.replace('/', '_').replace(':', '_')


def process_authors(author_list):
    """Process author list to expand names."""
    # Simple implementation - just return the original list
    return [author.split() for author in author_list]


@dataclass
class Paper:
    """Base class for a paper holding title, author list and an expanded author list names, useful when running search.

    Fields:
        title (str): the title.
        abstract (str): abstract.
        author_list (List[str]): the list of authors' *last names*
        expanded_author_list (List[List[str]]): the list of authors last name, each names being expanded to alternatives when necessary (eg composed names)
    """
    doi: str = ""
    title: str = ""
    abstract: str = ""
    author_list: List[str] = field(default_factory=list)
    pub_date: str = ""
    embedding: Optional[List[float]] = None
    tags: Dict[str, Any] = field(default_factory=dict)

    def asdict(self):
        return asdict(self)

    @classmethod
    def fromdict(cls, data):
        return cls(**data)

    def save(self, directory: Path):
        if self.doi:
            doi_dir = Path(directory) / stringify_doi(self.doi)
            doi_dir.mkdir(parents=True, exist_ok=True)
            file_path = doi_dir / "paper.json"
            with open(file_path, 'w') as jf:
                json.dump(self.asdict(), jf, indent=4)
        else:
            raise ValueError(f"Cannot save a paper without a DOI: {self.title, self.author_list}")

    @classmethod
    def load(cls, doi_dir: Path):
        assert doi_dir.is_dir(), f"Directory {doi_dir} does not exist."
        file_path = doi_dir / "paper.json"
        with open(file_path, 'r') as f:
            data = json.load(f)
        return cls.fromdict(data)

    def __getitem__(self, item):
        return getattr(self, item)


@dataclass
class BioRxivArticle(Paper):
    """extract the biorxiv metadata from the API response"""
    author_corresponding: str = ""
    author_corresponding_institution: str = ""
    version: str = ""
    type: str = ""
    license: str = ""
    category: str = ""
    published: str = ""
    server: str = ""
    jatsxml_link: str = ""

    data: InitVar[Optional[Dict[str, Any]]] = None

    def __post_init__(self, data: Optional[Dict[str, Any]]):
        if data:
            # only a subset of the data fields are used
            self.doi = data['doi']
            self.title = data['title']
            self.abstract = data['abstract']
            self.author_list = data['authors']
            self.author_corresponding = data['author_corresponding']
            self.author_corresponding_institution = data['author_corresponding_institution']
            self.pub_date = data['date']
            self.version = data['version']
            self.type = data['type']
            self.license = data['license']
            self.category = data['category']
            self.published = data['published']
            self.server = data['server']
            self.jatsxml_link = data.get('jatsxml', '')

    def __str__(self):
        authors = ", ".join(self.author_list)
        s = f"{authors} ({self.pub_date}). {self.title} {self.server} {self.doi}"
        return s


@dataclass
class PubMedArticle(Paper):
    """A published article retrieved from PubMed.
    It assumes that PubMed results are returned in XML format using ResultType=Core
    In addition to the fields inherited from Paper, it contains publishing information such as doi, journal names etc...

    Args:
        xml (Element): the XML Element parsed from the results returned by PubMed.

    Fields:
        title (str): the title.
        abstract (str): abstract.
        author_list (List[str]): the list of authors' *last names*
        expanded_author_list (List[List[str]]): the list of authors last name, each names being expanded to alternatives when necessary (eg composed names)
        doi (str): the DOI of the published paper.
        pmid (str): the PMID identifier in PubMed.
        pub_type (str): whether a preprint, journal article, letter, book
        pub_date (str): date of publishing
        journal_name (str): the full-length journal title.
        journal_abbr (str): the abbreviated journal title as it appears in PubMed.
        abstract (str): the abstract.
        citations (int): the citation number obtained from Scopus.
        preprint_published_doi (str): for preprint only; the doi of the journal paper if already published.
    """
    pmid: str = ""
    pub_type: List[str] = field(default_factory=list)
    is_preprint: bool = False
    preprint_published_doi: str = ""
    year: str = ""
    journal_name: str = ""
    journal_abbr: str = ""
    citations: int = 0
    author_list: List[Dict[str, str]] = field(default_factory=list)
    expanded_author_list: List[List[str]] = field(default_factory=list)
    equal_contrib: List[Dict[str, str]] = field(default_factory=list)

    xml: InitVar[_Element] = None

    def __post_init__(self, xml: Optional[_Element] = None):
        if xml is not None:
            medline_citation = xml.find('MedlineCitation')
            article = medline_citation.find('Article')
            self.pmid = medline_citation.findtext('PMID', '')
            self.pub_type = [t.text.lower() for t in article.findall('PublicationTypeList/PublicationType', [])]
            self.is_preprint = 'preprint' in self.pub_type
            self.journal_name = article.findtext('Journal/Title', '')
            self.journal_abbr = article.findtext('Journal/ISOAbbreviation', '')
            date = medline_citation.xpath('ArticleDate | DateRevised')
            if date:
                date = date[0]
                self.year = date.findtext('Year', '')
                month = date.findtext('Month', '')
                day = date.findtext('Day', '')
                self.pub_date = '-'.join([self.year, month, day]) if self.year else ''
            else:
                # Handle missing date gracefully - set defaults instead of triggering debugger
                self.year = ''
                self.pub_date = ''
            # self.doi = article.findtext('ELocationID[@EIdType="doi"]', '')
            self.doi = xml.findtext('PubmedData/ArticleIdList/ArticleId[@IdType="doi"]', '')
            abstract_text_nodes = article.findall('Abstract/AbstractText', [])
            if abstract_text_nodes:
                self.abstract = ' '.join(
                    ''.join(abstract_text_node.itertext())
                    for abstract_text_node in abstract_text_nodes
                )
            self.title = innertext(article.find('ArticleTitle', ''))  # to avoid innert tags to break the text, common to have italics for example
            author_list = article.findall('AuthorList/Author')
            self.author_list = [
                {
                    "lastname": au.findtext('LastName', ''),
                    "forename": au.findtext('ForeName', ''),
                    "initials": au.findtext('Initials', ''),
                    "identifier": au.findtext('Identifier', ''),
                    "affiliation": [a.text for a in au.findall('AffiliationInfo/Affiliation', [])],
                    "equal_contrib": "Y" if au.get("EqualContrib") == "Y" else "",
                }
                for au in author_list
            ]
            self.expanded_author_list = process_authors([a["lastname"] for a in self.author_list])
            equal_contrib = article.findall('AuthorList/Author[@EqualContrib="Y"]', [])
            self.equal_contrib = [
                {
                    "lastname": au.findtext('LastName', ''),
                    "forename": au.findtext('ForeName', ''),
                    "initials": au.findtext('Initials', ''),
                    "identifier": au.findtext('Identifier', ''),
                    "affiliation": au.findtext('AffiliationInfo/Affiliation', ''),
                }
                for au in equal_contrib
            ]

    def __str__(self):
        authors = ", ".join([f"{a['lastname']}-{a['forename']}" for a in self.author_list])
        s = f"{authors} ({self.year}). {self.title} {self.journal_name} {self.doi}"
        return s


class Resource:

    REST_URL: str = ''
    HEADERS: Dict[str, str] = {}

    """Base class to represent a Resource."""
    def __init__(
        self,
        email: str = "thomas.lemberger@embo.org",
        content_type: str = "application/x-www-form-urlencoded"
    ) -> None:
        self.HEADERS["From"] = email
        self.HEADERS["Content-Type"] = content_type
        self.HEADERS["User-Agent"] = "Python-requests"

    @retry(stop=stop_after_attempt(6), wait=wait_exponential(multiplier=1, min=2, max=60))
    def _get(self, endpoint: str, params: Optional[Dict[str, str]] = None, resp_format: str = "json"):
        url = self.REST_URL + endpoint
        response = requests.get(url, params=params, headers=self.HEADERS) #, timeout=60)
        attempts = 1
        try:
            response.raise_for_status()
        except HTTPError:
            logger.error(f'Error at attempt #{attempts}) with {response.url}. Retrying...')
            attempts += 1
        return self.format(response, resp_format)

    @retry(stop=stop_after_attempt(6), wait=wait_exponential(multiplier=1, min=2, max=60))
    def _post(self, endpoint: str, data: Optional[Dict[str, str]] = None, resp_format: str = "json") -> Dict[str, Any]:
        url = self.REST_URL + endpoint
        attempts = 1
        response = requests.post(url, data=data, headers=self.HEADERS, timeout=30)  # EuropePMC accepts only POST
        try:
            response.raise_for_status()
        except HTTPError:
            logger.warning(f'Error at attempt #{attempts}) with {response.url}. Retrying...')
            attempts += 1
        return self.format(response, resp_format)

    def format(self, response, resp_format):
        if resp_format == "text":
            return response.text
        elif resp_format == "json":
            return response.json()
        elif resp_format == "xml":
            try:
                bytes_response = response.text.encode('utf-8')
                xml = fromstring(bytes_response)
                return xml
            except ParseError as e:
                logger.error(f'Could not parse XML from {response.url}')
                raise e
        else:
            logger.error(f'Unknown format {resp_format}, returning text')
            return response.text


class BioRxiv(Resource):
    """A class to represent the BioRxiv/MedRxiv API."""

    def __init__(
        self,
        rest_url: str = 'https://api.biorxiv.org',  # could also be https://api.medrxiv.org; they both point to the same API
        server_name: str = 'biorxiv',  # this needs to be changed to 'medrxiv' for fetching medRxiv preprints
        *args,
        **kwargs,
    ) -> None:
        assert rest_url in ['https://api.biorxiv.org', 'https://api.medrxiv.org']
        assert server_name in ['biorxiv', 'medrxiv']
        self.REST_URL = rest_url
        self.server_name = server_name
        super().__init__(*args, **kwargs)

    def get_preprint(self, doi: str) -> BioRxivArticle:
        """Get the preprint full text from the Bio- or MedRxiv API.
        Args:
            doi: The DOI of the article to get.
        Returns:
            The article.
        """
        endpoint_biorxiv = f'/details/{self.server_name}/{doi}'
        response_bio = self._get(endpoint_biorxiv)
        status = response_bio['messages'][0]['status']
        preprint = None
        if status == 'ok':
            data = response_bio['collection'][-1]  # take last version
            preprint = BioRxivArticle(data=data)
        else:
            logger.error(f"status={status}")
        return preprint

    def _retrieve(
        self,
        endpoint_biorxiv: str,
        limit: int = 5,
        most_recent_version_only: bool = True
    ) -> List[BioRxivArticle]:
        cursor = 0
        preprints = []
        # {
        #     status: "ok",
        #     interval: "2018-08-21:2018-08-28",
        #     cursor: 0,
        #     count: 100,
        #     count_new_papers: 450,
        #     total: 630
        # }
        while cursor < limit:
            response_bio = self._get(f"{endpoint_biorxiv}/{cursor}")
            status = response_bio['messages'][0]['status']
            if status == 'ok':
                count = response_bio['messages'][0].get('count', 1)
                total = min(int(response_bio['messages'][0].get('total', 0)), limit)
                logger.info(f"Processing {count} of {total} preprints in {self.server_name} (cursor: {cursor}).")
                n = min(count, limit - cursor)
                cursor += count
                if response_bio['collection']:
                    preprints += [BioRxivArticle(data=data) for data in response_bio['collection'][:n]]
                else:
                    logger.warning(f"{self.server_name} says: {response_bio.get('messages')}")

                if cursor >= total:
                    break
            else:
                logger.error(f"status={status}")
                break
        if most_recent_version_only:
            logger.info(f"Removing duplicates from {len(preprints)} preprints.")
            preprints = self._remove_duplicates(preprints)
        return preprints

    def _remove_duplicates(self, preprints: List[BioRxivArticle]) -> List[BioRxivArticle]:
        most_recent = []
        df = pd.DataFrame({
            "doi": [p.doi for p in preprints],
            "version": [p.version for p in preprints],
        })
        for doi in df.doi.unique():
            idx = df[df.doi == doi].sort_values(by='version', ascending=False).index[0]
            most_recent.append(preprints[idx])
        return most_recent

    def in_interval(self, interval: str, limit: int = 5, most_recent_version_only: bool = True) -> List[BioRxivArticle]:
        start, end = interval.split(':')
        endpoint = f'/details/{self.server_name}/{start}/{end}'
        preprints = self._retrieve(endpoint, limit=limit, most_recent_version_only=most_recent_version_only)
        return preprints

    # for compatibility
    def search(self, query: str, limit: int = 5, most_recent_version_only: bool = True) -> List[BioRxivArticle]:
        preprints = self.in_interval(query, limit=limit, most_recent_version_only=most_recent_version_only)
        return preprints
    
    # def by_category(self, category: str, limit: int = 100, most_recent_version_only: bool = True) -> List[BioRxivArticle]:
    #     """
    #     Retrieve preprints by BioRxiv category.
    #     Args:
    #         category: The category name (as used by BioRxiv API, e.g. 'biochemistry').
    #         limit: Maximum number of preprints to fetch.
    #         most_recent_version_only: If True, only keep the most recent version per DOI.
    #     Returns:
    #         List of BioRxivArticle objects.
    #     """
    #     endpoint = f"/details/{self.server_name}/category/{category}"
    #     preprints = self._retrieve(endpoint, limit=limit, most_recent_version_only=most_recent_version_only)
    #     return preprints    


class PubMed(Resource):

    REST_URL = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils'
    SORT_ORDER_OPTIONS = ['pub_date', 'relevance', 'Author', 'JournalName']
    PUBMED_API_LIMIT = 10_000
    API_KEY=NCBI_API_KEY

    def _esearch(self, query: str, sort: str):
        # create a query on the server
        params_esearch = {
            'term': query,
            'db': 'pubmed',
            'usehistory': 'y',
            'sort': sort,
            'api_key': self.API_KEY,
        }
        # response_esearch = self._get(endpoint="/esearch.fcgi", params=params_esearch, resp_format="xml")
        response_esearch = self._post(endpoint="/esearch.fcgi", data=params_esearch, resp_format="xml")
        query_key = response_esearch.findtext('QueryKey')
        web_env = response_esearch.findtext('WebEnv')
        count = response_esearch.findtext('Count')
        count = int(count) if count is not None else 0
        assert query_key and web_env, f"Query key {query_key} or WebEnv {web_env} not found."
        return query_key, web_env, count

    def _efetch(self, query_key: str, web_env: str, retstart: int, retmax: int):
        params_efetch = {
            'db': 'pubmed',
            'query_key': query_key,
            'WebEnv': web_env,
            'rettype': 'abstract',
            'retmode': 'xml',
            'retstart': retstart,
            'retmax': retmax,
            'api_key': self.API_KEY,
        }
        # response = self._get(endpoint="/efetch.fcgi", params=params_efetch, resp_format="xml")
        response = self._post(endpoint="/efetch.fcgi", data=params_efetch, resp_format="xml")
        return response

    def retrieve(self, query_key, web_env, limit:int  = 5, first_occurence_only: bool = True):
        dois_seen = set()
        batch_size = min(limit, self.PUBMED_API_LIMIT)
        for retstart in range(0, limit, batch_size):
            response_efetch = self._efetch(query_key, web_env, retstart, batch_size)
            article_list = []
            if response_efetch is None:
                return article_list
            else:
                try:
                    articles_xml = response_efetch.xpath('PubmedArticle')
                    article_list = [PubMedArticle(xml=x) for x in articles_xml]
                except ParseError:
                    logger.error(f"XML parse error in efetch with: {query_key}, {web_env}, {retstart}, {batch_size}")
                    return

                for article in article_list:
                    # skip article if first_occurence_only is True and we have already returned an article with the same DOI.
                    # Ignore this rule for articles without DOI.
                    if first_occurence_only and article.doi:
                        if article.doi not in dois_seen:
                            dois_seen.add(article.doi)
                    yield article

                if len(article_list) < batch_size:
                    logger.debug(f"End of results reached.")
                    return

    def search(
        self,
        query: str,
        limit: int = 5,
        sort: str = 'pub_date',  # 'relevance' or 'pub_date' or 'Author' or 'JournalName'
        first_occurence_only: bool = True,
    ) -> List[PubMedArticle]:
        """
        Search PubMed for articles matching a query.

        Args:
            query: The PubMed query to search for.
            limit: The maximum number of articles to return.
            sort: The sort order of the results. One of 'relevance' or 'pub_date' or 'Author' or 'JournalName', defaults to 'pub_date'.
            first_occurence_only: If True, only the first occurence of each article is returned. The article DOI is used to determine if two articles are the same. Which version of an article is returned depends on the sort order. Defaults to True.
        """
        assert limit > 0, f"Limit must be > 0."
        query_key, web_env, _ = self._esearch(query, sort)
        time.sleep(1)  # small time delay to make sure the efetch is ready with web_env and query_key
        results = list(self.retrieve(query_key, web_env, limit, first_occurence_only))
        return results


@dataclass
class CrossrefArticle(Paper):
    """Crossref article class."""
    journal: str = ""
    
    
    def save(self, cache_dir: Path):
        """Save the article to cache directory."""
        folder_name = stringify_doi(self.doi)
        article_dir = cache_dir / folder_name
        article_dir.mkdir(exist_ok=True)
        
        # Save as JSON
        with open(article_dir / "paper.json", "w") as f:
            json.dump(asdict(self), f, indent=2)
    
    @classmethod
    def load(cls, cache_dir: Path):
        """Load article from cache directory."""
        with open(cache_dir / "paper.json", "r") as f:
            data = json.load(f)
        return cls(**data)


class Crossref:
    """Crossref API client."""
    
    def __init__(self):
        self.base_url = "https://api.crossref.org/works"
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def get_work(self, doi: str) -> Optional[CrossrefArticle]:
        """Get a single work by DOI."""
        try:
            # Clean DOI
            clean_doi = doi.replace("https://doi.org/", "").replace("http://dx.doi.org/", "")
            
            url = f"{self.base_url}/{clean_doi}"
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            work = data.get("message", {})
            
            if not work:
                return None
            
            # Extract authors
            authors = []
            for author in work.get("author", []):
                given = author.get("given", "")
                family = author.get("family", "")
                if given and family:
                    authors.append(f"{given} {family}")
                elif family:
                    authors.append(family)
            
            # Extract date
            date_parts = work.get("published-print", {}).get("date-parts", [[]])
            if not date_parts or not date_parts[0]:
                date_parts = work.get("published-online", {}).get("date-parts", [[]])
            
            date_str = ""
            if date_parts and date_parts[0]:
                date_str = "-".join(str(part) for part in date_parts[0])
            
            return CrossrefArticle(
                doi=clean_doi,
                title=work.get("title", [""])[0] if work.get("title") else "",
                author_list=authors,
                abstract=work.get("abstract", ""),
                journal=work.get("container-title", [""])[0] if work.get("container-title") else "",
                pub_date=date_str,
                
            )
            
        except Exception as e:
            logger.error(f"Error fetching DOI {doi}: {e}")
            return None
