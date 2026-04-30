import pytest
from lib.api_tools import PubMed
import os


def test_pubmed_simple_search():
    """Test simple PubMed search with real API"""
    # Check if NCBI_API_KEY is set
    if not os.getenv("NCBI_API_KEY"):
        pytest.skip("NCBI_API_KEY environment variable not set")
    
    pubmed = PubMed()
    
    # Search for "creb1" - a common gene/protein name
    results = pubmed.search("creb1", limit=3, sort='relevance')
    
    # Verify we get some results
    assert len(results) > 0, "Expected at least one result for 'creb1' search"
    
    # Verify the structure of results
    for result in results:
        assert hasattr(result, 'title'), "Result should have a title"
        assert hasattr(result, 'doi'), "Result should have a doi attribute"
        assert isinstance(result.title, str), "Title should be a string"
        assert len(result.title) > 0, "Title should not be empty"
    
    print(f"Found {len(results)} results for 'creb1' search")
    for i, result in enumerate(results[:2]):  # Print first 2 results
        print(f"Result {i+1}: {result.title}")
        if result.doi:
            print(f"  DOI: {result.doi}")


def test_pubmed_search_with_pmid():
    """Test PubMed search with a specific PMID"""
    # Check if NCBI_API_KEY is set
    if not os.getenv("NCBI_API_KEY"):
        pytest.skip("NCBI_API_KEY environment variable not set")
    
    pubmed = PubMed()
    
    # Search for a specific PMID (36914897 from the Google test)
    results = pubmed.search("36914897[PMID]", limit=1, sort='relevance')
    
    # Verify we get exactly one result
    assert len(results) == 1, (
        f"Expected exactly one result for PMID 36914897, got {len(results)}"
    )
    
    result = results[0]
    expected_doi = "10.1038/s41477-023-01372-6"
    assert result.doi == expected_doi, f"Expected DOI {expected_doi}, got {result.doi}"
    
    print(f"Found result for PMID 36914897: {result.title}")
    print(f"DOI: {result.doi}")


def test_pubmed_api_key_required():
    """Test that PubMed API requires API key"""
    # Temporarily unset the API key
    original_key = os.getenv("NCBI_API_KEY")
    if original_key:
        os.environ.pop("NCBI_API_KEY")
    
    try:
        pubmed = PubMed()
        # This should raise an error or fail in some way
        with pytest.raises(Exception):
            pubmed.search("creb1", limit=1)
    finally:
        # Restore the original API key
        if original_key:
            os.environ["NCBI_API_KEY"] = original_key
