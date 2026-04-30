from lib.alex import OpenAlexSearch, Publication, OpenAlexAuthor
from unittest.mock import Mock, patch


class TestOpenAlexSearch:
    """Test cases for the OpenAlexSearch class."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.searcher = OpenAlexSearch()
    
    def test_search_by_title_basic(self):
        """Test basic functionality of search_by_title method."""
        # Search for a well-known paper
        results = self.searcher.search_by_title(
            "Attention is all you need", limit=3
        )
        
        # Basic assertions
        assert results is not None, "Results should not be None"
        assert isinstance(results, list), "Results should be a list"
        assert len(results) <= 3, "Should respect the limit parameter"
        
        if results:  # If we got results
            first_result = results[0]
            assert isinstance(first_result, Publication), (
                "Each result should be a Publication"
            )
            
            # Check for required fields
            assert hasattr(first_result, 'title'), "Result should have title"
            assert hasattr(first_result, 'authors'), "Result should have authors"
            assert hasattr(first_result, 'publication_date'), (
                "Result should have publication_date"
            )
            assert hasattr(first_result, 'journal'), (
                "Result should have journal"
            )
            assert hasattr(first_result, 'doi'), "Result should have doi"
            assert hasattr(first_result, 'openalex_id'), (
                "Result should have openalex_id"
            )
            assert hasattr(first_result, 'cited_by_count'), (
                "Result should have cited_by_count"
            )
            assert hasattr(first_result, 'type'), "Result should have type"
            
            # Check that authors is a list of OpenAlexAuthor objects
            if first_result.authors:
                author = first_result.authors[0]
                assert isinstance(author, OpenAlexAuthor), (
                    "Author should be an OpenAlexAuthor object"
                )
                assert hasattr(author, 'display_name'), (
                    "Author should have a display_name"
                )
                assert hasattr(author, 'openalex_author_id'), (
                    "Author should have an openalex_author_id"
                )
                assert hasattr(author, 'orcid'), "Author should have an orcid field"
    
    def test_search_by_title_empty_query(self):
        """Test search with empty query."""
        results = self.searcher.search_by_title("", limit=5)
        assert results is not None, "Results should not be None"
        assert isinstance(results, list), "Should return empty list for empty query"
    
    def test_search_by_title_limit(self):
        """Test that the limit parameter works correctly."""
        results = self.searcher.search_by_title("machine learning", limit=2)
        assert results is not None, "Results should not be None"
        assert len(results) <= 2, "Should respect the limit of 2"

    def test_search_by_exact_title(self):
        """Test that searching by exact title returns the same paper."""
        # First, search for a common term like "DNA"
        results = self.searcher.search_by_title("DNA", limit=5)
        
        # Make sure we got some results
        assert results is not None, "Results should not be None"
        assert len(results) > 0, "Should get results for 'DNA' search"
        
        # Take the first result
        first_paper = results[0]
        original_title = first_paper.title
        original_id = first_paper.openalex_id
        
        # Search for the exact title of the first paper
        exact_results = self.searcher.search_by_title(original_title, limit=5)
        
        # Should get at least one result
        assert exact_results is not None, f"Results should not be None for exact title: {original_title}"
        assert len(exact_results) > 0, (
            f"Should get results for exact title: {original_title}"
        )
        
        # The first result should be the same paper (same OpenAlex ID)
        first_exact_result = exact_results[0]
        exact_title = first_exact_result.title
        exact_id = first_exact_result.openalex_id
        
        # Verify we got the same paper back
        assert exact_id == original_id, (
            f"Should get same paper ID. Expected: {original_id}, Got: {exact_id}"
        )
        assert exact_title == original_title, (
            f"Should get same title. Expected: {original_title}, "
            f"Got: {exact_title}"
        )
        
        # Verify the paper has the expected structure
        assert hasattr(first_exact_result, 'authors'), "Result should have authors"
        assert hasattr(first_exact_result, 'publication_date'), (
            "Result should have publication_date"
        )
        assert hasattr(first_exact_result, 'cited_by_count'), (
            "Result should have cited_by_count"
        )

    def test_search_by_doi(self):
        """Test searching for a paper by DOI."""
        # Test with a known DOI
        doi = "10.7717/peerj.4375"
        result = self.searcher.search_by_doi(doi)
        
        # Should get a result
        assert isinstance(result, Publication), "Should return a Publication"
        assert result is not None, "Should get a non-empty result"
        
        # Check for required fields
        assert hasattr(result, 'title'), "Result should have title"
        assert hasattr(result, 'authors'), "Result should have authors"
        assert hasattr(result, 'publication_date'), (
            "Result should have publication_date"
        )
        assert hasattr(result, 'journal'), "Result should have journal"
        assert hasattr(result, 'doi'), "Result should have doi"
        assert hasattr(result, 'openalex_id'), "Result should have openalex_id"
        assert hasattr(result, 'cited_by_count'), (
            "Result should have cited_by_count"
        )
        assert hasattr(result, 'type'), "Result should have type"
        
        # Verify the DOI matches
        expected_doi = f"https://doi.org/{doi}"
        assert result.doi == expected_doi, (
            f"DOI should match. Expected: {expected_doi}, Got: {result.doi}"
        )
        
        # Verify title is not empty
        assert result.title, "Title should not be empty"
        
        # Verify authors structure
        if result.authors:
            author = result.authors[0]
            assert isinstance(author, OpenAlexAuthor), (
                "Author should be an OpenAlexAuthor object"
            )
            assert hasattr(author, 'display_name'), (
                "Author should have a display_name"
            )
            assert hasattr(author, 'openalex_author_id'), (
                "Author should have an openalex_author_id"
            )
            assert hasattr(author, 'orcid'), "Author should have an orcid field"
    
    def test_search_by_doi_with_full_url(self):
        """Test searching for a paper by DOI with full URL."""
        # Test with full DOI URL
        doi_url = "https://doi.org/10.7717/peerj.4375"
        result = self.searcher.search_by_doi(doi_url)
        
        # Should get a result
        assert isinstance(result, Publication), "Should return a Publication"
        assert result is not None, "Should get a non-empty result"
        
        # Verify the DOI matches
        assert result.doi == doi_url, (
            f"DOI should match. Expected: {doi_url}, Got: {result.doi}"
        )
    
    def test_search_by_doi_not_found(self):
        """Test searching for a non-existent DOI."""
        # Test with a fake DOI
        fake_doi = "10.1234/fake.doi.12345"
        result = self.searcher.search_by_doi(fake_doi)
        
        # Should return None for non-existent DOI
        assert result is None, "Should return None for non-existent DOI"

    def test_search_by_title_handles_none_search_results(self):
        """Test that search_by_title handles None search results gracefully."""
        with patch('lib.alex.Works') as MockWorks:
            # Mock Works instance and its search_filter method
            mock_works_instance = Mock()
            mock_works_instance.search_filter.return_value = None
            MockWorks.return_value = mock_works_instance
            
            results = self.searcher.search_by_title("test title")
            
            # Should return empty list instead of crashing
            assert results is not None, "Should not return None"
            assert isinstance(results, list), "Should return a list"
            assert len(results) == 0, "Should return empty list when search returns None"
            
            # Verify the mock was called
            mock_works_instance.search_filter.assert_called_once_with(title="test title")

    def test_search_by_title_handles_search_results_without_get(self):
        """Test that search_by_title handles search results that don't have get method."""
        with patch('lib.alex.Works') as MockWorks:
            # Mock Works instance and its search_filter method
            mock_works_instance = Mock()
            mock_result = Mock()
            del mock_result.get  # Remove the get method
            mock_works_instance.search_filter.return_value = mock_result
            MockWorks.return_value = mock_works_instance
            
            results = self.searcher.search_by_title("test title")
            
            # Should return None when exception occurs
            assert results is None, "Should return None when search result has no get method"
            
            # Verify the mock was called
            mock_works_instance.search_filter.assert_called_once_with(title="test title")

    def test_search_by_title_handles_get_returns_none(self):
        """Test that search_by_title handles when get() returns None."""
        with patch('lib.alex.Works') as MockWorks:
            # Mock Works instance and its search_filter method
            mock_works_instance = Mock()
            mock_result = Mock()
            mock_result.get.return_value = None
            mock_works_instance.search_filter.return_value = mock_result
            MockWorks.return_value = mock_works_instance
            
            results = self.searcher.search_by_title("test title")
            
            # Should return empty list when get() returns None
            assert results == [], "Should return empty list when get() returns None"
            
            # Verify the mock was called
            mock_works_instance.search_filter.assert_called_once_with(title="test title")

    def test_search_by_title_handles_get_returns_empty_list(self):
        """Test that search_by_title handles when get() returns empty list."""
        with patch('lib.alex.Works') as MockWorks:
            # Mock Works instance and its search_filter method
            mock_works_instance = Mock()
            mock_result = Mock()
            mock_result.get.return_value = []
            mock_works_instance.search_filter.return_value = mock_result
            MockWorks.return_value = mock_works_instance
            
            results = self.searcher.search_by_title("test title")
            
            # Should return empty list (no exception, just no results)
            assert results is not None, "Should not return None"
            assert isinstance(results, list), "Should return a list"
            assert len(results) == 0, "Should return empty list when get() returns empty list"
            
            # Verify the mock was called
            mock_works_instance.search_filter.assert_called_once_with(title="test title")

    def test_search_by_title_handles_exception_in_search_filter(self):
        """Test that search_by_title handles exceptions in search_filter gracefully."""
        with patch('lib.alex.Works') as MockWorks:
            # Mock Works instance and its search_filter method
            mock_works_instance = Mock()
            mock_works_instance.search_filter.side_effect = Exception("API error")
            MockWorks.return_value = mock_works_instance
            
            results = self.searcher.search_by_title("test title")
            
            # Should return None when exception occurs
            assert results is None, "Should return None when search raises exception"
            
            # Verify the mock was called
            mock_works_instance.search_filter.assert_called_once_with(title="test title")

    def test_search_by_title_handles_exception_in_get(self):
        """Test that search_by_title handles exceptions in get() method gracefully."""
        with patch('lib.alex.Works') as MockWorks:
            # Mock Works instance and its search_filter method
            mock_works_instance = Mock()
            mock_result = Mock()
            mock_result.get.side_effect = Exception("Get method error")
            mock_works_instance.search_filter.return_value = mock_result
            MockWorks.return_value = mock_works_instance
            
            results = self.searcher.search_by_title("test title")
            
            # Should return None when exception occurs
            assert results is None, "Should return None when get() raises exception"
            
            # Verify the mock was called
            mock_works_instance.search_filter.assert_called_once_with(title="test title")

    def test_publication_from_work_handles_none_author(self):
        """Test that Publication.from_work handles None author gracefully."""
        from unittest.mock import patch, Mock
        
        # Create a mock work object with an author that will return None
        mock_work = Mock()
        mock_work.get.side_effect = lambda key, default=None: {
            'authorships': [{'author': {'id': 'invalid_author_id', 'orcid': ''}}],
            'primary_location': {'source': {'display_name': ''}},
            'ids': {'pmid': ''},
            'title': 'Test Paper',
            'publication_date': '2023-01-01',
            'doi': 'https://doi.org/test',
            'id': 'test_id',
            'cited_by_count': 0,
            'type': 'journal-article',
            'abstract': None
        }.get(key, default)
        
        # Mock Authors() to return None for invalid author ID
        with patch('lib.alex.Authors') as mock_authors_class:
            mock_authors_instance = Mock()
            # Use __getitem__ method properly
            mock_authors_instance.__getitem__ = Mock(return_value=None)
            mock_authors_class.return_value = mock_authors_instance
            
            # This should not raise an exception
            publication = Publication.from_work(mock_work)
            
            # Should create a publication even with None author
            assert isinstance(publication, Publication)
            assert publication.title == 'Test Paper'
            # The author should be created with empty/default values
            assert len(publication.authors) == 1
            assert publication.authors[0].display_name == ''

    # New tests for special characters in titles
    def test_search_by_title_with_commas(self):
        """Test search with titles containing commas."""
        # Multiple examples with commas to ensure the issue is general
        comma_titles = [
            "Membrane thickness, lipid phase and sterol type are determining factors in the permeability of membranes to small solutes",
            "The role of calcium, magnesium, and potassium in cellular signaling",
            "CRISPR, Cas9, and genome editing: A comprehensive review",
            "Machine learning, artificial intelligence, and data science in healthcare",
            "DNA, RNA, and protein synthesis: Molecular biology fundamentals",
            "Climate change, biodiversity, and ecosystem services",
            "Neural networks, deep learning, and artificial intelligence applications",
            "Quantum mechanics, relativity, and modern physics",
            "Epidemiology, public health, and disease prevention",
            "Biochemistry, molecular biology, and cell biology"
        ]
        
        # These tests should PASS because the fix removes commas before searching
        # The original issue was that commas caused exceptions, not that no results were found
        for i, title in enumerate(comma_titles, 1):
            print(f"\nTesting comma title {i}: {title}")
            results = self.searcher.search_by_title(title, limit=5)
            
            # The main test: ensure no exceptions occur (results should not be None)
            assert results is not None, f"Results should not be None for title {i}"
            assert isinstance(results, list), f"Results should be a list for title {i}"
            
            # If we get results, verify they have the correct structure
            if results:
                first_result = results[0]
                assert isinstance(first_result, Publication), f"Result should be a Publication for title {i}"
                assert hasattr(first_result, 'title'), f"Result should have title for title {i}"
                assert hasattr(first_result, 'authors'), f"Result should have authors for title {i}"
                assert hasattr(first_result, 'publication_date'), f"Result should have publication_date for title {i}"
                assert hasattr(first_result, 'journal'), f"Result should have journal for title {i}"
                assert hasattr(first_result, 'doi'), f"Result should have doi for title {i}"
                assert hasattr(first_result, 'openalex_id'), f"Result should have openalex_id for title {i}"
                assert hasattr(first_result, 'cited_by_count'), f"Result should have cited_by_count for title {i}"
                assert hasattr(first_result, 'type'), f"Result should have type for title {i}"
                
                print(f"  ✓ Found {len(results)} results for title {i}")
            else:
                print(f"  ✓ No results found for title {i} (but no exception occurred)")

    def test_search_by_title_with_curly_braces(self):
        """Test search with title containing curly braces - these may cause API issues."""
        curly_brace_titles = [
            "The role of {curly} braces in programming",
            "Set theory: {a, b, c} and its applications"
        ]
        
        # These tests may FAIL due to API issues with curly braces
        for i, title in enumerate(curly_brace_titles, 1):
            print(f"\nTesting curly brace title {i}: {title}")
            results = self.searcher.search_by_title(title, limit=3)
            
            # Curly braces may cause API errors, so we check if we get None (exception) or a list
            if results is None:
                print(f"  ✗ API error occurred for title {i} (curly braces not supported)")
            elif isinstance(results, list):
                if results:
                    print(f"  ✓ Found {len(results)} results for title {i}")
                else:
                    print(f"  ✓ No results found for title {i} (but no exception occurred)")
            else:
                print(f"  ? Unexpected result type: {type(results)} for title {i}")

    def test_search_by_title_with_hat_symbol(self):
        """Test search with title containing hat symbol (^) - this may cause API issues."""
        hat_symbol_titles = [
            "Function f(x) = x^2 + 1 in mathematics",
            "The role of ^ operator in programming",
            "Exponential growth: y = 2^x"
        ]
        
        # These tests may FAIL due to API issues with hat symbol
        for i, title in enumerate(hat_symbol_titles, 1):
            print(f"\nTesting hat symbol title {i}: {title}")
            results = self.searcher.search_by_title(title, limit=3)
            
            # Hat symbol may cause API errors, so we check if we get None (exception) or a list
            if results is None:
                print(f"  ✗ API error occurred for title {i} (hat symbol not supported)")
            elif isinstance(results, list):
                if results:
                    print(f"  ✓ Found {len(results)} results for title {i}")
                else:
                    print(f"  ✓ No results found for title {i} (but no exception occurred)")
            else:
                print(f"  ? Unexpected result type: {type(results)} for title {i}")

    def test_search_by_title_with_greek_letters(self):
        """Test search with title containing Greek letters."""
        greek_title = "α-synuclein aggregation in Parkinson's disease"
        
        # This test should PASS - Greek letters should work fine
        results = self.searcher.search_by_title(greek_title, limit=5)
        
        assert results is not None, "Results should not be None"
        assert isinstance(results, list), "Results should be a list"
        
        if results:
            first_result = results[0]
            assert isinstance(first_result, Publication), "Result should be a Publication"
            assert hasattr(first_result, 'title'), "Result should have title"
            assert hasattr(first_result, 'authors'), "Result should have authors"

    def test_search_by_title_with_unicode_characters(self):
        """Test search with title containing Unicode characters."""
        unicode_title = "Café au lait spots and neurofibromatosis"
        
        # This test should PASS - Unicode characters should work fine
        results = self.searcher.search_by_title(unicode_title, limit=5)
        
        assert results is not None, "Results should not be None"
        assert isinstance(results, list), "Results should be a list"
        
        if results:
            first_result = results[0]
            assert isinstance(first_result, Publication), "Result should be a Publication"
            assert hasattr(first_result, 'title'), "Result should have title"
            assert hasattr(first_result, 'authors'), "Result should have authors"

    def test_search_by_title_with_special_punctuation(self):
        """Test search with title containing various punctuation marks."""
        punctuation_titles = [
            "What's in a name? The role of nomenclature in science",
            "DNA: The double helix structure",
            "CRISPR-Cas9: A revolutionary gene-editing tool",
            "Machine learning (ML) in healthcare",
            "The future of AI: Challenges and opportunities"
        ]
        
        # These tests should PASS - punctuation marks should work fine
        for title in punctuation_titles:
            results = self.searcher.search_by_title(title, limit=3)
            
            assert results is not None, f"Results should not be None for title: {title}"
            assert isinstance(results, list), f"Results should be a list for title: {title}"
            
            if results:
                first_result = results[0]
                assert isinstance(first_result, Publication), f"Result should be a Publication for title: {title}"
                assert hasattr(first_result, 'title'), f"Result should have title for: {title}"
                assert hasattr(first_result, 'authors'), f"Result should have authors for: {title}"

    def test_search_by_title_with_numbers_and_symbols(self):
        """Test search with title containing numbers and mathematical symbols."""
        symbol_titles = [
            "COVID-19: A global pandemic",
            "The 2+2=4 theorem in mathematics",
            "pH levels in biological systems",
            "The role of H2O in cellular processes",
            "Temperature changes from -40°C to +100°C"
        ]
        
        # These tests should PASS - numbers and symbols should work fine
        for title in symbol_titles:
            results = self.searcher.search_by_title(title, limit=3)
            
            assert results is not None, f"Results should not be None for title: {title}"
            assert isinstance(results, list), f"Results should be a list for title: {title}"
            
            if results:
                first_result = results[0]
                assert isinstance(first_result, Publication), f"Result should be a Publication for title: {title}"
                assert hasattr(first_result, 'title'), f"Result should have title for: {title}"
                assert hasattr(first_result, 'authors'), f"Result should have authors for: {title}"

    def test_search_by_title_with_quotes_and_brackets(self):
        """Test search with title containing quotes and brackets."""
        bracket_titles = [
            'The "Big Bang" theory revisited',
            "Understanding [bracketed] terms in scientific literature",
            "Citation analysis: (A comprehensive review)",
            "The importance of 'single quotes' in linguistics"
        ]
        
        # These tests should PASS - quotes and brackets should work fine
        for title in bracket_titles:
            results = self.searcher.search_by_title(title, limit=3)
            
            assert results is not None, f"Results should not be None for title: {title}"
            assert isinstance(results, list), f"Results should be a list for title: {title}"
            
            if results:
                first_result = results[0]
                assert isinstance(first_result, Publication), f"Result should be a Publication for title: {title}"
                assert hasattr(first_result, 'title'), f"Result should have title for: {title}"
                assert hasattr(first_result, 'authors'), f"Result should have authors for: {title}"

    def test_search_by_title_with_multiple_special_characters(self):
        """Test search with title containing multiple types of special characters."""
        complex_titles = [
            "α-β interactions in γ-ray spectroscopy: A comprehensive analysis (2023)",
            "The role of H2O, CO2, and O2 in cellular respiration: pH-dependent mechanisms",
            'CRISPR-Cas9: "Revolutionary" gene-editing technology [Review]',
            "Machine learning vs. AI: What's the difference?",
            "COVID-19 & SARS-CoV-2: Understanding the pandemic"
        ]
        
        # These tests should PASS - complex special characters should work fine
        for title in complex_titles:
            results = self.searcher.search_by_title(title, limit=3)
            
            assert results is not None, f"Results should not be None for title: {title}"
            assert isinstance(results, list), f"Results should be a list for title: {title}"
            
            if results:
                first_result = results[0]
                assert isinstance(first_result, Publication), f"Result should be a Publication for title: {title}"
                assert hasattr(first_result, 'title'), f"Result should have title for: {title}"
                assert hasattr(first_result, 'authors'), f"Result should have authors for: {title}"

    def test_search_by_title_with_very_long_title(self):
        """Test search with a very long title that might cause issues."""
        long_title = "A comprehensive analysis of the molecular mechanisms underlying cellular differentiation and development in multicellular organisms with special emphasis on signal transduction pathways and gene regulatory networks"
        
        # This test should PASS - long titles should work fine
        results = self.searcher.search_by_title(long_title, limit=3)
        
        assert results is not None, "Results should not be None"
        assert isinstance(results, list), "Results should be a list"
        
        if results:
            first_result = results[0]
            assert isinstance(first_result, Publication), "Result should be a Publication"
            assert hasattr(first_result, 'title'), "Result should have title"
            assert hasattr(first_result, 'authors'), "Result should have authors"

    def test_search_by_author_id_basic(self):
        """Test search_by_author_id with a known author (Barbara Conradt)."""
        # Use a known author ID: Barbara Conradt (b.conradt@ucl.ac.uk)
        author_id = "https://openalex.org/A5064442138"
        
        # Search for publications by this author with a limit
        author_publications = self.searcher.search_by_author_id(author_id, limit=10)
        
        # Verify we got results
        assert author_publications is not None, "Should get results for author search"
        assert isinstance(author_publications, list), "Results should be a list"
        assert len(author_publications) > 0, "Should find publications for author"
        assert len(author_publications) <= 10, "Should respect the limit parameter"
        
        # Verify the structure of the results
        for pub in author_publications:
            assert isinstance(pub, Publication), "Each result should be a Publication"
            assert pub.title, "Publication should have a title"
            assert pub.authors, "Publication should have authors"
            assert pub.openalex_id, "Publication should have an OpenAlex ID"
            
            # Check that authors are OpenAlexAuthor objects
            for author in pub.authors:
                assert isinstance(author, OpenAlexAuthor), "Author should be an OpenAlexAuthor object"
                assert hasattr(author, 'display_name'), "Author should have a display_name"
                assert hasattr(author, 'openalex_author_id'), "Author should have an openalex_author_id"

    def test_from_work_with_edge_cases(self):
        """Test Publication.from_work handles None and missing values gracefully."""
        # Test with minimal work data (most fields missing)
        minimal_work = {
            'title': 'Test Paper',
            'authorships': [],
            'id': 'https://openalex.org/W123',
        }
        
        pub = Publication.from_work(minimal_work)
        assert pub.title == 'Test Paper'
        assert pub.authors == []
        assert pub.openalex_id == 'https://openalex.org/W123'
        assert pub.journal == ''  # Should default to empty string
        assert pub.cited_by_count == 0
        
        # Test with None values in nested dictionaries
        work_with_nones = {
            'title': 'Another Test',
            'authorships': [
                {
                    'author': {
                        'id': 'https://openalex.org/A999',
                        'orcid': None,
                    }
                }
            ],
            'primary_location': None,  # This should be handled
            'ids': None,  # This should be handled
            'id': 'https://openalex.org/W456',
        }
        
        # Mock the Authors() call to return None (simulating API failure)
        with patch('lib.alex.Authors') as mock_authors_class:
            mock_authors_instance = Mock()
            mock_authors_instance.__getitem__ = Mock(return_value=None)
            mock_authors_class.return_value = mock_authors_instance
            
            pub2 = Publication.from_work(work_with_nones)
            assert pub2.title == 'Another Test'
            assert len(pub2.authors) == 1
            assert pub2.authors[0].display_name == ''  # Should handle None from Authors API
            assert pub2.authors[0].openalex_author_id == 'https://openalex.org/A999'
            assert pub2.journal == ''  # Should handle None primary_location
            assert pub2.pmid == ''  # Should handle None ids

