import re
from unittest.mock import Mock, patch
from lib.google import GoogleSearcher
import pytest


class TestGoogleSearcher:
    """Test cases for GoogleSearcher"""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        with patch('lib.google.GOOGLE_API_KEY', 'test_key'):
            with patch('lib.google.GOOGLE_CX', 'test_cx'):
                self.searcher = GoogleSearcher()
    
    def test_search_paper_basic(self):
        """Test basic functionality of search_paper method."""
        # Mock the API response
        mock_response = Mock()
        mock_response.json.return_value = {
            'items': [
                {
                    'title': 'Test Paper Title',
                    'link': 'https://example.com/paper1',
                    'snippet': 'This is a test paper about...',
                    'displayLink': 'example.com'
                },
                {
                    'title': 'Another Test Paper',
                    'link': 'https://example.com/paper2',
                    'snippet': 'Another test paper...',
                    'displayLink': 'example.com'
                }
            ]
        }
        mock_response.raise_for_status.return_value = None
        
        with patch('requests.get', return_value=mock_response):
            results = self.searcher.search_paper("Test paper", 2)
            
            assert len(results) == 2
            assert results[0]['title'] == 'Test Paper Title'
            assert results[0]['rank'] == 1
            assert results[1]['title'] == 'Another Test Paper'
            assert results[1]['rank'] == 2


def test_search_paper_simple():
    """Test the simple search function."""
    with patch('lib.google.GOOGLE_API_KEY', 'test_key'):
        with patch('lib.google.GOOGLE_CX', 'test_cx'):
            searcher = GoogleSearcher()
    
    # Mock the API response
    mock_response = Mock()
    mock_response.json.return_value = {
        'items': [
            {
                'title': 'Test Paper',
                'link': 'url',
                'snippet': 'Test snippet',
                'displayLink': 'example.com'
            }
        ]
    }
    mock_response.raise_for_status.return_value = None
    
    with patch('requests.get', return_value=mock_response):
        results = searcher.search_paper("Test paper", 1)
        assert len(results) == 1
        assert results[0]['title'] == 'Test Paper'


def test_google_powered_pubmed_search_by_title():
    """Test google_powered_pubmed_search_by_tittle with real PubMed API"""
    with patch('lib.google.GOOGLE_API_KEY', 'test_key'):
        with patch('lib.google.GOOGLE_CX', 'test_cx'):
            searcher = GoogleSearcher()
    
    # Mock Google search response to return a real PubMed link
    mock_google_response = Mock()
    mock_google_response.json.return_value = {
        'items': [
            {
                'title': 'Evolution of DELLA functions by rewiring of associated transcriptional networks',
                'link': 'https://pubmed.ncbi.nlm.nih.gov/36914897/',
                'snippet': 'This is a test paper about...',
                'displayLink': 'pubmed.ncbi.nlm.nih.gov'
            }
        ]
    }
    mock_google_response.raise_for_status.return_value = None
    
    with patch('requests.get', return_value=mock_google_response):
        result = searcher.google_powered_pubmed_search_by_tittle(
            "Evolution of DELLA functions by rewiring of associated transcriptional networks"
        )
        
        # Verify the result using real PubMed API
        assert result == "10.1038/s41477-023-01372-6"


def test_google_powered_pubmed_search_with_pmc_link():
    """Test google_powered_pubmed_search_by_tittle with PMC link"""
    with patch('lib.google.GOOGLE_API_KEY', 'test_key'):
        with patch('lib.google.GOOGLE_CX', 'test_cx'):
            searcher = GoogleSearcher()
    
    # Mock Google search response to return a PMC link
    # PMC4339124 corresponds to PMID 25691551
    mock_google_response = Mock()
    mock_google_response.json.return_value = {
        'items': [
            {
                'title': 'A THEMIS:SHP1 complex promotes T-cell survival',
                'link': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC4339124/',
                'snippet': 'Test snippet about the paper',
                'displayLink': 'pmc.ncbi.nlm.nih.gov'
            }
        ]
    }
    mock_google_response.raise_for_status.return_value = None
    
    with patch('requests.get', return_value=mock_google_response):
        result = searcher.google_powered_pubmed_search_by_tittle(
            "A THEMIS:SHP1 complex promotes T-cell survival"
        )
        
        # Verify that we get a DOI back (real PubMed API call)
        # PMC4339124 should resolve to DOI 10.15252/embj.201387725
        assert result == "10.15252/embj.201387725"


def test_google_powered_pubmed_search_no_google_results():
    """Test when Google search returns no results"""
    with patch('lib.google.GOOGLE_API_KEY', 'test_key'):
        with patch('lib.google.GOOGLE_CX', 'test_cx'):
            searcher = GoogleSearcher()
    
    # Mock empty Google search response
    mock_google_response = Mock()
    mock_google_response.json.return_value = {'items': []}
    mock_google_response.raise_for_status.return_value = None
    
    with patch('requests.get', return_value=mock_google_response):
        result = searcher.google_powered_pubmed_search_by_tittle("Non-existent Paper")
        
        assert result == ""


def test_google_powered_pubmed_search_no_pubmed_results():
    """Test when PubMed query returns no results"""
    with patch('lib.google.GOOGLE_API_KEY', 'test_key'):
        with patch('lib.google.GOOGLE_CX', 'test_cx'):
            searcher = GoogleSearcher()
    
    # Mock Google search response
    mock_google_response = Mock()
    mock_google_response.json.return_value = {
        'items': [
            {
                'title': 'Test Paper Title',
                'link': 'https://pubmed.ncbi.nlm.nih.gov/99999999/',
                'snippet': 'This is a test paper about...',
                'displayLink': 'pubmed.ncbi.nlm.nih.gov'
            }
        ]
    }
    mock_google_response.raise_for_status.return_value = None
    
    with patch('requests.get', return_value=mock_google_response):
            result = searcher.google_powered_pubmed_search_by_tittle("Test Paper Title")
            
            assert result == ""


def test_google_powered_pubmed_search_invalid_pubmed_id():
    """Test when the PubMed link doesn't contain a valid ID"""
    with patch('lib.google.GOOGLE_API_KEY', 'test_key'):
        with patch('lib.google.GOOGLE_CX', 'test_cx'):
            searcher = GoogleSearcher()
    
    # Mock Google search response with invalid PubMed link
    mock_google_response = Mock()
    mock_google_response.json.return_value = {
        'items': [
            {
                'title': 'Test Paper Title',
                'link': 'https://pubmed.ncbi.nlm.nih.gov/',
                'snippet': 'This is a test paper about...',
                'displayLink': 'pubmed.ncbi.nlm.nih.gov'
            }
        ]
    }
    mock_google_response.raise_for_status.return_value = None
    
    with patch('requests.get', return_value=mock_google_response):
        result = searcher.google_powered_pubmed_search_by_tittle("Test Paper Title")
        
        assert result == ""


def test_benchmark_google_powered_pubmed_search_by_title():
    """Use titles not found in OpenAlex to benchmark Google-powered search of PubMed"""
    list_of_titles = [
        "The New York Times",
        "Evolution of DELLA functions by rewiring of associated transcriptional networks",
        "A caspase-ECT-2 RhoGEF axis contributes to the cell size threshold for apoptotic cell death in developing Caenorhabditis elegans.",
        "C. elegans ced-3 Caspase is required in neuroblasts for asymmetric divisions that generate cells programmed to die.",
        "HDACs act on ribosomal DNA to control the yeast replication program and the competition between origins for limiting initiation factors",
        "Topoisomerase 1 suppresses replication stress and genomic instability by preventing interference between replication and transcription",
        "Id1 stabilises epiblast identity by sensing delays in Nodal activation and adjusting the timing of differentiation",
        "A Yap-dependent mechano-regulatory program sustains cell migration for embryo axis assembly",
        "cis-regulatory logic of Shh expression reveals common history of unpaired and paired fins",
        "Chromatin state transitions in the Drosophila intestinal lineage reveal principles of cell type specification",
        "The rRNA m6A methyltransferase METTL5 is involved in pluripotency and developmental programs",
        "Exo1 recruits Cdc5 polo kinase to MutLgamma to ensure efficient meiotic crossover formation",
        "Histone propionylation is a novel mark of active chromatin",
        
    ]
    
    # list_of_journals = [
    #     "Nature Plants",
    #     "PLoS Biology", 
    #     "Genetics",
    #     "Molecular Cell",
    #     "Nature Cell Biology",
    #     "Developmental Cell",
    #     "Nature Communications",
    #     "Nature Genetics",
    #     "Developmental Cell"
    # ]
    
    expected_pubmed_links = [
        "no link, just testing",
        "https://pubmed.ncbi.nlm.nih.gov/36914897/",
        "https://pubmed.ncbi.nlm.nih.gov/36201522/",
        "https://pubmed.ncbi.nlm.nih.gov/30194072/",
        "https://pubmed.ncbi.nlm.nih.gov/24856221/",
        "https://pubmed.ncbi.nlm.nih.gov/19838172/",
        "https://pubmed.ncbi.nlm.nih.gov/31204172/",
        "https://pubmed.ncbi.nlm.nih.gov/37193708/",
        "https://pubmed.ncbi.nlm.nih.gov/29556077/",
        "https://pubmed.ncbi.nlm.nih.gov/38056452/",
        "https://pubmed.ncbi.nlm.nih.gov/32217665/",
        "https://pubmed.ncbi.nlm.nih.gov/33199619/",
        "https://pubmed.ncbi.nlm.nih.gov/29058708/"
        ""
    ]

    successful_links = 0
    total_searches = len(list_of_titles)
    not_found_titles = []
    
    for i in range(len(list_of_titles)):
        title = list_of_titles[i]
        expected_link = expected_pubmed_links[i]
        print(f"\n--- Search {i+1}/{total_searches} ---")
        print(f"Title: {title[:80]}...")
        searcher = GoogleSearcher()
        results = searcher.search_paper(title, 10)  # max_results=10
        if len(results) > 0:
            # Scan results to find the first PubMed or PMC link and its rank
            pubmed_result = None
            for result in results:
                if re.match(r'https://(pubmed|pmc)\.ncbi\.nlm\.nih\.gov/', result['link']):
                    pubmed_result = result
                    break
            
            if pubmed_result:
                actual_link = pubmed_result['link']
                actual_rank = pubmed_result['rank']
                actual_title = pubmed_result['title']
                print(f"   PubMed/PMC result found at rank {actual_rank}: {actual_title[:60]}...")
                print(f"      Link: {actual_link}")
                if actual_link == expected_link:
                    successful_links += 1
                    print(f"   ✅ Expected link found!")
                else:
                    not_found_titles.append(title)
                    print(f"   ❌ Expected link not found.")
            else:
                not_found_titles.append(title)
                print(f"   ❌ No PubMed/PMC link found in results")
        else:
            not_found_titles.append(title)
            print(f"❌ No results found")

    # Print summary
    print(f"\n=== BENCHMARK SUMMARY ===")
    print(f"Total searches: {total_searches}")
    print(f"Correct links: {successful_links}/{len(expected_pubmed_links)} ({successful_links/len(expected_pubmed_links)*100:.1f}%)")
    print(f"Not found titles: {not_found_titles}")
    
    # Assert minimum success rate (adjust as needed)
    assert successful_links >= 7, f"Expected at least 7 correct links, got {successful_links}"


def test_google_search_api_alive():
    """Test if Google Custom Search API is working with real API calls"""
    try:
        searcher = GoogleSearcher()
        print("✅ GoogleSearcher initialized successfully")
    except ValueError as e:
        pytest.skip(f"Google API keys not configured: {e}")
    
    # Try a simple search that should return results
    # Use the histone propionylation paper title to test specific paper search
    search_title = "Histone propionylation is a novel mark of active chromatin"
    results = searcher.search_paper(search_title, 10)  # max_results=10
    
    print(f"Found {len(results)} results for the histone propionylation paper")
    
    # Check if any PubMed articles are in the results
    pubmed_results = [r for r in results if 'pubmed.ncbi.nlm.nih.gov' in r['link']]
    print(f"PubMed results found: {len(pubmed_results)}")
    for i, result in enumerate(pubmed_results):
        print(f"  PubMed result {i+1}: {result['title']}")
        print(f"    Link: {result['link']}")
        print(f"    Rank: {result['rank']}")
    
    # Check for Nature papers
    nature_results = [r for r in results if 'nature.com' in r['link']]
    print(f"Nature results found: {len(nature_results)}")
    for i, result in enumerate(nature_results):
        print(f"  Nature result {i+1}: {result['title']}")
        print(f"    Link: {result['link']}")
        print(f"    Rank: {result['rank']}")
    
    # Show all results
    print("\nAll results:")
    for i, result in enumerate(results):
        print(f"  Result {i+1}: {result['title']}")
        print(f"    Link: {result['link']}")
        print(f"    Rank: {result['rank']}")
    
    # Verify we get some results
    expected_msg = "Expected at least one result for the histone propionylation paper search"
    assert len(results) > 0, expected_msg
    
    # Verify the structure of results
    for i, result in enumerate(results):
        print(f"Result {i+1}: {result['title']}")
        print(f"  Link: {result['link']}")
        print(f"  Rank: {result['rank']}")
        
        assert 'title' in result, "Result should have a title"
        assert 'link' in result, "Result should have a link"
        assert 'rank' in result, "Result should have a rank"
        assert isinstance(result['title'], str), "Title should be a string"
        assert len(result['title']) > 0, "Title should not be empty"
        assert isinstance(result['link'], str), "Link should be a string"
        assert len(result['link']) > 0, "Link should not be empty"
    
    print("✅ Google Custom Search API is working correctly!")


def test_google_search_api_debug():
    """Debug test to understand why Google Custom Search API is returning 0 results"""
    try:
        searcher = GoogleSearcher()
        print("✅ GoogleSearcher initialized successfully")
        print(f"API Key configured: {'Yes' if searcher.api_key else 'No'}")
        print(f"Custom Search Engine ID configured: {'Yes' if searcher.cx else 'No'}")
    except ValueError as e:
        pytest.skip(f"Google API keys not configured: {e}")
    
    # Try a simple search and capture the raw response
    search_title = "cancer"
    
    import requests
    
    params = {
        'key': searcher.api_key,
        'cx': searcher.cx,
        'q': search_title,
        'num': 3
    }
    
    print(f"Making request to: {searcher.base_url}")
    print(f"Parameters: {params}")
    
    try:
        response = requests.get(searcher.base_url, params=params)
        print(f"Response status code: {response.status_code}")
        print(f"Response headers: {dict(response.headers)}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"Response data keys: {list(data.keys())}")
            
            if 'items' in data:
                items = data['items']
                print(f"Number of items returned: {len(items)}")
                for i, item in enumerate(items[:2]):
                    print(f"Item {i+1}: {item}")
            else:
                print(f"Full response: {data}")
        else:
            print(f"Error response: {response.text}")
            
    except Exception as e:
        print(f"Exception occurred: {e}")
