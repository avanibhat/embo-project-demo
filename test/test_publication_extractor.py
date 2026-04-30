#!/usr/bin/env python3
"""
Test script for the PublicationExtractor class.
"""
import pandas as pd
from unittest.mock import patch, MagicMock

from lib.extraction import PublicationExtractor


def create_test_dataframe():
    """Create a test DataFrame for testing the DataFrame-based method"""
    test_data = [
        {
            'id': '1', 'last_name': 'Author1', 
            'first_name_plus_initials': 'A. B.',
            'publications_blob': 'Test Paper 1 by Author1 et al. (2023) Nature, DOI: 10.1038/test1'
        },
        {
            'id': '2', 'last_name': 'Author2', 
            'first_name_plus_initials': 'C. D.',
            'publications_blob': 'Test Paper 2 by Author2 et al. (2022) Science, DOI: 10.1126/test2'
        },
        {
            'id': '3', 'last_name': 'Author3', 
            'first_name_plus_initials': 'E. F.',
            'publications_blob': ''  # Empty publications
        }
    ]
    return pd.DataFrame(test_data)


@patch('scripts.pubs.SimpleAIParser')
def test_publication_extractor_dataframe_method(mock_ai_parser_class):
    """Test the PublicationExtractor DataFrame-based method with mocked AI parser"""
    
    # Setup mock AI parser
    mock_ai_parser = MagicMock()
    mock_ai_parser_class.return_value = mock_ai_parser
    
    # Mock the parse_publications_with_ai method
    mock_ai_parser.parse_publications_with_ai.side_effect = [
        [  # For Author1
            {
                'title': 'Test Paper 1',
                'authors': ['Author1, A.B.', 'Author2, C.D.'],
                'year': 2023,
                'journal': 'Nature',
                'doi': '10.1038/test1',
                'pmid': '12345',
                'raw_text': 'Test Paper 1 by Author1 et al. (2023) Nature'
            }
        ],
        [  # For Author2
            {
                'title': 'Test Paper 2',
                'authors': ['Author2, C.D.', 'Author3, E.F.'],
                'year': 2022,
                'journal': 'Science',
                'doi': '10.1126/test2',
                'pmid': '67890',
                'raw_text': 'Test Paper 2 by Author2 et al. (2022) Science'
            }
        ],
        []  # For Author3 (empty publications)
    ]
    
    # Create extractor
    extractor = PublicationExtractor()
    
    # Create test DataFrame
    test_df = create_test_dataframe()
    
    try:
        print("Testing PublicationExtractor DataFrame-based method...")
        
        # Extract publications using DataFrame
        publications_df = extractor.extract_publications_from_dataframe(test_df)
        
        # Display results
        print(f"\nExtracted {len(publications_df)} publications")
        print(f"From {publications_df['original_row_id'].nunique()} unique authors")
        
        if len(publications_df) > 0:
            print("\nSample publications:")
            sample_cols = ['title', 'authors', 'year', 'journal']
            print(publications_df.head(3)[sample_cols])
            
            # Check data types and structure
            print(f"\nDataFrame shape: {publications_df.shape}")
            print(f"Columns: {list(publications_df.columns)}")
            
            # Basic validation
            assert 'title' in publications_df.columns, "Missing 'title' column"
            assert 'authors' in publications_df.columns, "Missing 'authors' column"
            assert 'year' in publications_df.columns, "Missing 'year' column"
            assert 'journal' in publications_df.columns, "Missing 'journal' column"
            assert 'doi' in publications_df.columns, "Missing 'doi' column"
            assert 'pmid' in publications_df.columns, "Missing 'pmid' column"
            
            # Verify expected results
            assert len(publications_df) == 2, f"Expected 2 publications, got {len(publications_df)}"
            assert publications_df['original_row_id'].nunique() == 2, f"Expected 2 authors, got {publications_df['original_row_id'].nunique()}"
            
            print("\n✅ All required columns present")
            print("✅ PublicationExtractor DataFrame-based method test passed!")
            
        else:
            print("⚠️  No publications extracted - this might be expected if the file is empty")
            
        return True
        
    except Exception as e:
        print(f"❌ Error during DataFrame-based testing: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_publication_extractor():
    """Test the PublicationExtractor with test data file"""
    
    # Create extractor
    extractor = PublicationExtractor()
    
    # Test with the test data file
    test_file = "test/data/test-membership-file.xlsx"
    
    if not os.path.exists(test_file):
        print(f"Test file not found: {test_file}")
        print("Please ensure the test file exists in test/data directory.")
        return False
    
    try:
        # Extract publications
        print("Extracting publications from test file...")
        publications_df = extractor.extract_publications(test_file)
        
        # Display results
        print(f"\nExtracted {len(publications_df)} publications")
        print(f"From {publications_df['original_row_id'].nunique()} unique authors")
        
        if len(publications_df) > 0:
            print("\nSample publications:")
            sample_cols = ['title', 'authors', 'year', 'journal']
            print(publications_df.head(3)[sample_cols])
            
            # Check data types and structure
            print(f"\nDataFrame shape: {publications_df.shape}")
            print(f"Columns: {list(publications_df.columns)}")
            
            # Basic validation
            assert 'title' in publications_df.columns, "Missing 'title' column"
            assert 'authors' in publications_df.columns, "Missing 'authors' column"
            assert 'year' in publications_df.columns, "Missing 'year' column"
            assert 'journal' in publications_df.columns, "Missing 'journal' column"
            assert 'doi' in publications_df.columns, "Missing 'doi' column"
            assert 'pmid' in publications_df.columns, "Missing 'pmid' column"
            
            print("\n✅ All required columns present")
            print("✅ PublicationExtractor file-based method test passed!")
            
        else:
            print("⚠️  No publications extracted - this might be expected if the file is empty")
            
        return True
        
    except Exception as e:
        print(f"❌ Error during file-based testing: {e}")
        import traceback
        traceback.print_exc()
        return False

