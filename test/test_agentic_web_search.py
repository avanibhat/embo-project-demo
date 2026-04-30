import json
from lib.ai_tools import SimpleAgenticSearch


class TestSimpleAgenticSearch:
    """Test cases for the SimpleAgenticSearch class"""

    def setup_method(self):
        """Set up test fixtures"""
        self.web_search = SimpleAgenticSearch()

    def test_search_article_by_title_success(self):
        """Test successful web search for an article by title - simplified test"""
        # This is a simple test that verifies the method exists and returns expected structure
        # The real functionality is tested in the benchmark test
        result = self.web_search.search_article_by_title("The structure of the potassium channel: molecular basis of K+ conduction and selectivity")
        
        # Should return a dictionary with the expected keys
        assert isinstance(result, dict)
        assert "title" in result
        assert "journal" in result
        assert "doi" in result
        
        # Values should be either strings or None
        assert isinstance(result["title"], str)
        assert isinstance(result["journal"], str)
        assert isinstance(result["doi"], str)

    def test_search_article_by_title_not_found(self):
        """Test web search when article is not found - simplified test"""
        # Test with a clearly non-existent article
        result = self.web_search.search_article_by_title("This is a completely fake article that should not exist")
        
        # Should return a dictionary with the expected keys
        assert isinstance(result, dict)
        assert "title" in result
        assert "journal" in result
        assert "doi" in result
        
        # Values should be either strings or None
        assert result["title"] is None or isinstance(result["title"], str)
        assert result["journal"] is None or isinstance(result["journal"], str)
        assert result["doi"] is None or isinstance(result["doi"], str)

    def test_search_article_by_title_api_error(self):
        """Test web search error handling - simplified test"""
        # Test with empty string to trigger error handling
        result = self.web_search.search_article_by_title("")
        
        # Should return a dictionary with the expected keys
        assert isinstance(result, dict)
        assert "title" in result
        assert "journal" in result
        assert "doi" in result
        
        # Values should be either strings or None
        assert result["title"] is None or isinstance(result["title"], str)
        assert result["journal"] is None or isinstance(result["journal"], str)
        assert result["doi"] is None or isinstance(result["doi"], str)

    def test_search_article_by_title_empty_title(self):
        """Test web search with empty title"""
        result = self.web_search.search_article_by_title("")
        
        # Should handle empty title gracefully
        assert isinstance(result, dict)
        assert "title" in result
        assert "journal" in result
        assert "doi" in result

    def test_search_article_by_title_basic_functionality(self):
        """Test basic functionality without web search - just verify the method exists and returns expected structure"""
        # Test that the method exists and returns the expected structure
        result = self.web_search.search_article_by_title("test")
        
        # Should return a dictionary with the expected keys
        assert isinstance(result, dict)
        assert "title" in result
        assert "journal" in result
        assert "doi" in result
        
        # Values should be either strings or None
        assert result["title"] is None or isinstance(result["title"], str)
        assert result["journal"] is None or isinstance(result["journal"], str)
        assert result["doi"] is None or isinstance(result["doi"], str)


def test_benchmark_agentic_web_search_by_title():
    """Benchmark web search functionality using the same titles as Google search test"""
    # Use the same list of titles as in the Google search benchmark test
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
    
    # Expected DOIs - to be filled manually by the user
    expected_dois = [
        "",  # The New York Times - not a scientific article
        "10.1038/s41477-023-01372-6",  # DELLA functions paper
        "10.1371/journal.pbio.3001786",  # caspase-ECT-2 paper
        "10.1534/genetics.118.301500",  # C. elegans ced-3 paper
        "10.1016/j.molcel.2014.04.032",  # HDACs paper
        "10.1038/ncb1984",  # Topoisomerase 1 paper
        "10.1016/j.devcel.2019.05.032",  # Id1 paper
        "10.1038/s41467-023-38482-w",  # Yap-dependent paper
        "10.1038/s41588-018-0080-5",  # Shh expression paper
        "10.1016/j.devcel.2023.11.005",  # Chromatin state paper
        "10.1101/gad.333369.119",  # rRNA m6A paper
        "10.1073/pnas.2013012117",  # Exo1 paper
        "10.1038/nsmb.3490",  # Histone propionylation paper
    ]

    web_search = SimpleAgenticSearch()
    successful_searches = 0
    total_searches = len(list_of_titles)
    not_found_titles = []
    incorrect_dois = []
    
    print(f"\n{'='*100}")
    print("WEB SEARCH BENCHMARK TEST")
    print(f"{'='*100}")
    
    for i in range(len(list_of_titles)):
        title = list_of_titles[i]
        expected_doi = expected_dois[i]
        
        print(f"\n--- Search {i+1}/{total_searches} ---")
        print(f"Title: {title[:80]}...")
        print(f"Expected DOI: {expected_doi}")
        
        try:
            result = web_search.search_article_by_title(title)
            
            print(f"Result: {json.dumps(result, indent=2)}")
            
            if result["title"] and result["doi"]:
                actual_doi = result["doi"]
                actual_journal = result["journal"]
                
                print(f"   Found: {result['title'][:60]}...")
                print(f"   Journal: {actual_journal}")
                print(f"   DOI: {actual_doi}")
                
                if actual_doi == expected_doi:
                    successful_searches += 1
                    print(f"   ✅ Expected DOI found!")
                else:
                    incorrect_dois.append({
                        "title": title,
                        "expected": expected_doi,
                        "actual": actual_doi
                    })
                    print(f"   ❌ DOI mismatch. Expected: {expected_doi}, Got: {actual_doi}")
            else:
                not_found_titles.append(title)
                print(f"   ❌ Article not found or no DOI returned")
                
        except Exception as e:
            not_found_titles.append(title)
            print(f"   ❌ Error during search: {e}")

    # Print summary
    print(f"\n{'='*100}")
    print("BENCHMARK SUMMARY")
    print(f"{'='*100}")
    print(f"Total searches: {total_searches}")
    print(f"Correct DOIs: {successful_searches}/{len(expected_dois)} ({successful_searches/len(expected_dois)*100:.1f}%)")
    
    if not_found_titles:
        print(f"\nNot found titles ({len(not_found_titles)}):")
        for title in not_found_titles:
            print(f"  - {title[:60]}...")
    
    if incorrect_dois:
        print(f"\nIncorrect DOIs ({len(incorrect_dois)}):")
        for item in incorrect_dois:
            print(f"  - {item['title'][:40]}...")
            print(f"    Expected: {item['expected']}")
            print(f"    Got: {item['actual']}")
    
    # Assert minimum success rate (adjust as needed)
    assert successful_searches >= 7, f"Expected at least 7 correct DOIs, got {successful_searches}"
    
    print(f"\n✅ Benchmark test completed successfully!")
