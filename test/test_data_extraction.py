#!/usr/bin/env python3
"""
Test script for the DataExtraction class with mocked data.
"""

import pandas as pd
import pytest
from unittest.mock import patch, MagicMock

from scripts.data_extraction import DataExtraction


def create_mock_publications_data():
    """Create mock publications data for testing"""
    mock_data = [
        # Author 1 - all data present
        {
            'original_row_id': 0, 'embo_person_id': 1, 'title': 'Test Paper 1',
            'authors': 'Author1, A.B.; Author2, C.D.', 'year': 2023,
            'journal': 'Nature', 'doi': '10.1038/test1', 'pmid': '12345',
            'raw_text': 'Test Paper 1 by Author1 et al.'
        },
        {
            'original_row_id': 0, 'embo_person_id': 1, 'title': 'Test Paper 2',
            'authors': 'Author1, A.B.; Author3, E.F.', 'year': 2022,
            'journal': 'Science', 'doi': '10.1126/test2', 'pmid': '67890',
            'raw_text': 'Test Paper 2 by Author1 et al.'
        },
        # Author 2 - missing DOI
        {
            'original_row_id': 1, 'embo_person_id': 2, 'title': 'Test Paper 3',
            'authors': 'Author2, C.D.; Author4, G.H.', 'year': 2021,
            'journal': 'Cell', 'doi': None, 'pmid': None,
            'raw_text': 'Test Paper 3 by Author2 et al.'
        },
        # Author 3 - missing title
        {
            'original_row_id': 2, 'embo_person_id': 3, 'title': None,
            'authors': 'Author3, E.F.', 'year': 2020,
            'journal': 'PNAS', 'doi': '10.1073/test4', 'pmid': '11111',
            'raw_text': 'Test Paper 4 by Author3 et al.'
        },
        # Author 4 - all data present
        {
            'original_row_id': 3, 'embo_person_id': 4, 'title': 'Test Paper 5',
            'authors': 'Author4, G.H.', 'year': 2019,
            'journal': 'Nature', 'doi': '10.1038/test5', 'pmid': '22222',
            'raw_text': 'Test Paper 5 by Author4 et al.'
        },
        # Author 5 - missing both title and DOI
        {
            'original_row_id': 4, 'embo_person_id': 5, 'title': None,
            'authors': 'Author5, I.J.', 'year': 2018,
            'journal': 'Science', 'doi': None, 'pmid': None,
            'raw_text': 'Test Paper 6 by Author5 et al.'
        }
    ]
    return pd.DataFrame(mock_data)


def create_mock_source_data():
    """Create mock source data for testing"""
    mock_data = [
        {
            'embo_person_id': 1, 'last_name': 'Author1', 
            'first_name_plus_initials': 'A. B.',
            'publications_blob': 'Test Paper 1 by Author1 et al. (2023) Nature, DOI: 10.1038/test1\nTest Paper 2 by Author1 et al. (2022) Science, DOI: 10.1126/test2',
            'membership_status': 'Member'
        },
        {
            'embo_person_id': 2, 'last_name': 'Author2', 
            'first_name_plus_initials': 'C. D.',
            'publications_blob': 'Test Paper 3 by Author2 et al. (2021) Cell',
            'membership_status': 'Member'
        },
        {
            'embo_person_id': 3, 'last_name': 'Author3', 
            'first_name_plus_initials': 'E. F.',
            'publications_blob': 'Test Paper 4 by Author3 et al. (2020) PNAS, DOI: 10.1073/test4',
            'membership_status': 'Member'
        },
        {
            'embo_person_id': 4, 'last_name': 'Author4', 
            'first_name_plus_initials': 'G. H.',
            'publications_blob': 'Test Paper 5 by Author4 et al. (2019) Nature, DOI: 10.1038/test5',
            'membership_status': 'Member'
        },
        {
            'embo_person_id': 5, 'last_name': 'Author5', 
            'first_name_plus_initials': 'I. J.',
            'publications_blob': 'Test Paper 6 by Author5 et al. (2018) Science',
            'membership_status': 'Member'
        }
    ]
    return pd.DataFrame(mock_data)


def test_embo_person_id_uniqueness_validation():
    """Test that embo_person_id uniqueness validation works correctly"""
    
    # Test with valid data (unique embo_person_ids)
    valid_df = create_mock_source_data()
    extractor = DataExtraction(valid_df, validate_embo_person_id=True)
    # Should not raise any exception
    
    # Test with duplicate embo_person_ids
    duplicate_df = valid_df.copy()
    duplicate_df.loc[1, 'embo_person_id'] = 1  # Create duplicate
    
    with pytest.raises(ValueError, match="embo_person_id is not unique"):
        DataExtraction(duplicate_df, validate_embo_person_id=True)
    
    # Test with missing embo_person_id column
    missing_column_df = valid_df.drop(columns=['embo_person_id'])
    
    with pytest.raises(ValueError, match="embo_person_id column is missing"):
        DataExtraction(missing_column_df, validate_embo_person_id=True)
    
    # Test that validation can be disabled
    extractor_no_validation = DataExtraction(
        duplicate_df, validate_embo_person_id=False
    )
    # Should not raise any exception


@patch('scripts.data_extraction.PublicationExtractor')
def test_data_extraction_extract_and_save(mock_extractor_class):
    """Test the DataExtraction extract_and_save_publications method"""
    
    # Setup mock
    mock_extractor = MagicMock()
    mock_extractor_class.return_value = mock_extractor
    
    # Mock the extract_publications_from_dataframe method
    mock_extractor.extract_publications_from_dataframe.return_value = create_mock_publications_data()
    
    # Create test DataFrame
    test_df = create_mock_source_data()
    
    # Create extractor with the test DataFrame
    extractor = DataExtraction(test_df)
    
    # Test extraction and saving
    output_path = "test/cache/test_output.json"
    extractor.extract_and_save_publications(output_path)
    
    # Verify the result using the publications_df attribute
    result_df = extractor.publications_df
    assert len(result_df) == 6, f"Expected 6 publications, got {len(result_df)}"
    assert 'original_row_id' in result_df.columns, \
        "Result should have original_row_id column"
    assert 'title' in result_df.columns, "Result should have title column"
    assert 'doi' in result_df.columns, "Result should have doi column"
    
    # Verify that merged_df was created
    assert extractor.merged_df is not None, "merged_df should be created after extraction"


@patch('scripts.data_extraction.PublicationExtractor')
def test_data_extraction_quality_report(mock_extractor_class):
    """Test the DataExtraction extraction_quality_report method"""
    
    # Setup mock
    mock_extractor = MagicMock()
    mock_extractor_class.return_value = mock_extractor
    
    # Mock the extract_publications_from_dataframe method
    mock_extractor.extract_publications_from_dataframe.return_value = create_mock_publications_data()
    
    # Create test DataFrame
    test_df = create_mock_source_data()
    
    # Create extractor with the test DataFrame
    extractor = DataExtraction(test_df)
    
    # Extract publications first
    output_path = "test/cache/test_output.json"
    extractor.extract_and_save_publications(output_path)
    
    # Test quality report
    report = extractor.extraction_quality_report()
    
    # Verify report structure
    expected_keys = [
        'total_publications_extracted',
        'total_unique_authors',
        'authors_with_missing_titles',
        'authors_with_missing_dois',
        'authors_with_missing_both_title_and_doi',
        'empty_rows_in_source',
        'empty_publications_in_source_df',
        'titles_not_in_publications_blob',
        'titles_not_found_details'
    ]
    
    for key in expected_keys:
        assert key in report, f"Report missing key: {key}"
    
    # Verify some expected values
    assert report['total_publications_extracted'] == 6
    assert report['total_unique_authors'] == 5
    assert report['authors_with_missing_titles'] == 2  # Authors 3 and 5
    assert report['authors_with_missing_dois'] == 2    # Authors 2 and 5


def test_data_extraction_load_from_json():
    """Test the DataExtraction load_publications_from_json method"""
    
    # Create test DataFrame
    test_df = create_mock_source_data()
    extractor = DataExtraction(test_df)
    
    # Create a test JSON file
    test_publications_df = create_mock_publications_data()
    test_json_path = "test/cache/test_load.json"
    test_publications_df.to_json(test_json_path, orient='records')
    
    # Test loading from JSON
    extractor.load_publications_from_json(test_json_path)
    
    # Verify the loaded data
    assert extractor.publications_df is not None, \
        "publications_df should be set after loading"
    publications_df = extractor.publications_df  # type: ignore
    assert len(publications_df) == 6, \
        f"Expected 6 publications, got {len(publications_df)}"
    assert 'title' in publications_df.columns, \
        "Loaded data should have title column"
    assert 'doi' in publications_df.columns, \
        "Loaded data should have doi column"
    
    # Verify that merged_df was created
    assert extractor.merged_df is not None, \
        "merged_df should be created after loading"


def test_data_extraction_quality_report_without_extraction():
    """Test that extraction_quality_report raises an error when publications_df is not set"""
    
    # Create test DataFrame
    test_df = create_mock_source_data()
    extractor = DataExtraction(test_df)
    
    # Try to run quality report without extracting publications first
    with pytest.raises(AssertionError) as excinfo:
        extractor.extraction_quality_report()
    
    assert "Publications DataFrame is not loaded" in str(excinfo.value), \
        f"Expected specific error message, got: {excinfo.value}"


def test_data_extraction_merge_publications_with_source():
    """Test the merge_publications_with_source method"""
    
    # Create test DataFrames
    test_source_df = create_mock_source_data()
    test_publications_df = create_mock_publications_data()
    
    # Create extractor
    extractor = DataExtraction(test_source_df)
    extractor.publications_df = test_publications_df
    
    # Test merging
    merged_df = extractor.merge_publications_with_source()
    
    # Verify the merged DataFrame
    assert extractor.merged_df is not None, "merged_df should be set"
    assert len(extractor.merged_df) == 6, "merged_df should have 6 rows"
    
    # Check that source columns are present
    assert 'last_name' in extractor.merged_df.columns, "Source columns should be present"
    assert 'publications_blob' in extractor.merged_df.columns, "Source columns should be present"
    
    # Check that publication columns are present
    assert 'title' in extractor.merged_df.columns, "Publication columns should be present"
    assert 'doi' in extractor.merged_df.columns, "Publication columns should be present"


def test_data_extraction_save_publications_to_json():
    """Test the save_publications_to_json method"""
    
    # Create test DataFrames
    test_source_df = create_mock_source_data()
    test_publications_df = create_mock_publications_data()
    
    # Create extractor
    extractor = DataExtraction(test_source_df)
    extractor.publications_df = test_publications_df
    
    # Test saving to JSON
    test_json_path = "test/cache/test_save.json"
    extractor.save_publications_to_json(test_json_path)
    
    # Verify the file was created and can be loaded
    import os
    assert os.path.exists(test_json_path), "JSON file should be created"
    
    # Load and verify the saved data
    loaded_df = pd.read_json(test_json_path)
    assert len(loaded_df) == 6, "Saved data should have 6 rows"
    assert 'title' in loaded_df.columns, "Saved data should have title column"


if __name__ == "__main__":
    # Run tests
    test_embo_person_id_uniqueness_validation()
    print("✅ embo_person_id uniqueness validation test passed!")
    
    test_data_extraction_extract_and_save()
    print("✅ DataExtraction extract_and_save test passed!")
    
    test_data_extraction_quality_report()
    print("✅ DataExtraction quality report test passed!")
    
    test_data_extraction_load_from_json()
    print("✅ DataExtraction load from JSON test passed!")
    
    test_data_extraction_merge_publications_with_source()
    print("✅ DataExtraction merge publications test passed!")
    
    test_data_extraction_save_publications_to_json()
    print("✅ DataExtraction save to JSON test passed!")
    
    print("\n🎉 All tests passed!")



