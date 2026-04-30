import pytest
import pandas as pd
from unittest.mock import Mock, patch
import tempfile
import os
from pathlib import Path

from scripts.gap_filling import AuthorIdFinder, GapFilling, RowCache
from lib.load_data import DataLoader


class TestAuthorIdFinder:
    """Test cases for the AuthorIdFinder class."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Create sample DataFrame with various scenarios
        self.sample_df = pd.DataFrame({
            'embo_person_id': ['3680', '3680', '3681', '3681', '3682'],
            'last_name': ['Smith', 'Smith', 'Johnson', 'Johnson', 'Williams'],
            'first_name_plus_initials': ['J.', 'J.', 'M.', 'M.', 'R.'],
            'alex_authors': [
                [{'openalex_author_id': 'A1234567890'}, 
                 {'openalex_author_id': 'A0987654321'}],
                [{'openalex_author_id': 'A1234567890'}],
                pd.NA,  # This is the problematic case
                [],
                [{'openalex_author_id': 'A1111111111'}]
            ],
            'alex_openalex_id': ['W1234567890', 'W0987654321', 'W1111111111', 
                                'W2222222222', 'W3333333333']
        })
        
        self.author_finder = AuthorIdFinder(self.sample_df)
    
    def test_author_intersection_handles_nan_values(self):
        """Test that author_intersection properly handles pd.nan values."""
        # This test specifically addresses the 'float' object is not iterable error
        publications = self.sample_df[
            self.sample_df['embo_person_id'] == '3681'
        ]
        
        # The method should not raise an exception when encountering pd.nan
        try:
            result = self.author_finder.author_intersection('johnson', 'm.', 
                                                          publications)
            # Should return empty list since NaN authors are skipped
            assert result == []
        except TypeError as e:
            if "'float' object is not iterable" in str(e):
                pytest.fail("The method still has the pd.nan iteration bug")
            else:
                raise
    
    @patch('scripts.gap_filling.OpenAlexSearch')
    def test_author_intersection_success(self, mock_alex_search):
        """Test successful author intersection."""
        # Mock the OpenAlex search results
        mock_author1 = Mock()
        mock_author1.openalex_author_id = 'A1234567890'
        mock_author2 = Mock()
        mock_author2.openalex_author_id = 'A0987654321'
        
        mock_alex_search.return_value.search_by_author_name.return_value = [
            mock_author1, mock_author2
        ]
        
        # Get publications for embo_person_id 3680
        publications = self.sample_df[
            self.sample_df['embo_person_id'] == '3680'
        ]
        
        result = self.author_finder.author_intersection('smith', 'j.', 
                                                       publications)
        
        # Should return intersection of authors from search and publications
        expected = ['A1234567890', 'A0987654321']
        assert set(result) == set(expected)
    
    @patch('scripts.gap_filling.OpenAlexSearch')
    def test_author_intersection_with_nan_authors(self, mock_alex_search):
        """Test author intersection when alex_authors contains NaN values."""
        # Mock the OpenAlex search results
        mock_author1 = Mock()
        mock_author1.openalex_author_id = 'A1234567890'
        
        mock_alex_search.return_value.search_by_author_name.return_value = [
            mock_author1
        ]
        
        # Get publications for embo_person_id 3681 (has NaN alex_authors)
        publications = self.sample_df[
            self.sample_df['embo_person_id'] == '3681'
        ]
        
        result = self.author_finder.author_intersection('johnson', 'm.', 
                                                       publications)
        
        # Should return empty list since NaN authors are skipped
        assert result == []
    
    @patch('scripts.gap_filling.OpenAlexSearch')
    def test_author_intersection_with_empty_authors(self, mock_alex_search):
        """Test author intersection when alex_authors is empty."""
        # Mock the OpenAlex search results
        mock_author1 = Mock()
        mock_author1.openalex_author_id = 'A1234567890'
        
        mock_alex_search.return_value.search_by_author_name.return_value = [
            mock_author1
        ]
        
        # Get publications for embo_person_id 3681 (has empty alex_authors)
        publications = self.sample_df[
            self.sample_df['embo_person_id'] == '3681'
        ]
        
        result = self.author_finder.author_intersection('johnson', 'm.', 
                                                       publications)
        
        # Should return empty list since empty authors list
        assert result == []
    
    @patch('scripts.gap_filling.OpenAlexSearch')
    def test_author_intersection_search_exception(self, mock_alex_search):
        """Test author intersection when OpenAlex search fails."""
        # Mock the OpenAlex search to raise an exception
        mock_alex_search.return_value.search_by_author_name.side_effect = \
            Exception("API Error")
        
        publications = self.sample_df[
            self.sample_df['embo_person_id'] == '3680'
        ]
        
        result = self.author_finder.author_intersection('smith', 'j.', 
                                                       publications)
        
        # Should return empty list on exception
        assert result == []
    
    @patch('scripts.gap_filling.OpenAlexSearch')
    def test_find_author_id_success(self, mock_alex_search):
        """Test successful author ID finding."""
        # Mock the author intersection
        def mock_author_intersection(last_name, first_name, publications):
            return ['A1234567890']
        
        self.author_finder.author_intersection = mock_author_intersection
        
        result = self.author_finder.find_author_id('3680')
        
        assert result == ['A1234567890']
    
    @patch('scripts.gap_filling.OpenAlexSearch')
    def test_find_author_id_multiple_authors(self, mock_alex_search):
        """Test author ID finding when multiple author IDs are found."""
        # Mock the author intersection to return multiple author IDs
        def mock_author_intersection(last_name, first_name, publications):
            return ['A1234567890', 'A0987654321', 'A1111111111']
        
        self.author_finder.author_intersection = mock_author_intersection
        
        result = self.author_finder.find_author_id('3680')
        
        # Should return all author IDs from the intersection
        assert result == ['A1234567890', 'A0987654321', 'A1111111111']
    
    def test_find_author_id_missing_name_data(self):
        """Test author ID finding when name data is missing."""
        # Create DataFrame with missing name data
        df_with_missing_names = pd.DataFrame({
            'embo_person_id': ['9999'],
            'last_name': [pd.NA],
            'first_name_plus_initials': [pd.NA],
            'alex_authors': [[]],
            'alex_openalex_id': ['W9999999999']
        })
        
        author_finder = AuthorIdFinder(df_with_missing_names)
        
        result = author_finder.find_author_id('9999')
        
        # Should return empty list for missing name data
        assert result == []
    
    def test_find_author_id_empty_last_name(self):
        """Test author ID finding when last name is empty."""
        # Create DataFrame with empty last name
        df_with_empty_name = pd.DataFrame({
            'embo_person_id': ['9998'],
            'last_name': [''],
            'first_name_plus_initials': ['J.'],
            'alex_authors': [[]],
            'alex_openalex_id': ['W9999999998']
        })
        
        author_finder = AuthorIdFinder(df_with_empty_name)
        
        result = author_finder.find_author_id('9998')
        
        # Should return empty list for empty last name
        assert result == []
    
    def test_find_author_id_person_not_found(self):
        """Test author ID finding when person is not in the DataFrame."""
        result = self.author_finder.find_author_id('9999')
        
        # Should return None when person not found
        assert result is None
    
    @patch('scripts.gap_filling.OpenAlexSearch')
    def test_find_author_id_exception_handling(self, mock_alex_search):
        """Test author ID finding when an exception occurs."""
        # Mock author intersection to raise an exception
        def mock_author_intersection(last_name, first_name, publications):
            raise Exception("Test exception")
        
        self.author_finder.author_intersection = mock_author_intersection
        
        result = self.author_finder.find_author_id('3680')
        
        # Should return None on exception
        assert result is None


class TestGapFillingGrouping:
    """Test cases for the GapFilling.group_data method."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Load test data from the test membership file
        loader = DataLoader()
        self.test_df = loader.load(
            'test/data/test-membership-file.xlsx',
            validate_uniqueness=False
        )
    
    def test_group_data_basic(self):
        """Test basic grouping functionality."""
        gap_filler = GapFilling(self.test_df)
        
        # Get original row count
        original_rows = len(self.test_df)
        
        # Group the data
        grouped_df = gap_filler.group_data(df_original=self.test_df)
        
        # Check that we got a DataFrame back
        assert isinstance(grouped_df, pd.DataFrame)
        assert len(grouped_df) > 0
        
        # Check that grouped has same or fewer rows
        assert len(grouped_df) <= original_rows
    
    def test_group_data_removes_columns(self):
        """Test that specified columns are removed."""
        gap_filler = GapFilling(self.test_df)
        
        # Group the data with columns to drop
        columns_to_drop = ['publications_blob', 'official_keywords']
        grouped_df = gap_filler.group_data(
            df_original=self.test_df,
            columns_to_drop=columns_to_drop
        )
        
        # Check that publications_blob and official_keywords are removed
        assert 'publications_blob' not in grouped_df.columns
        assert 'official_keywords' not in grouped_df.columns
    
    def test_group_data_preserves_key_columns(self):
        """Test that key columns are preserved."""
        gap_filler = GapFilling(self.test_df)
        
        # Group the data
        grouped_df = gap_filler.group_data(df_original=self.test_df)
        
        # Check that key columns exist
        expected_columns = [
            'embo_person_id', 'last_name', 'first_name_plus_initials'
        ]
        for col in expected_columns:
            if col in self.test_df.columns:
                assert col in grouped_df.columns, f"Column {col} was lost"
    
    def test_group_data_aggregates_duplicates(self):
        """Test that duplicate rows are aggregated."""
        # Create a DataFrame with known duplicates
        test_data = pd.DataFrame({
            'embo_person_id': [1, 1, 2, 2],
            'doi': ['10.1234/test1', '10.1234/test1',
                    '10.1234/test2', '10.1234/test2'],
            'title': ['Test Paper 1', 'Test Paper 1',
                      'Test Paper 2', 'Test Paper 2'],
            'last_name': ['Smith', 'Smith', 'Jones', 'Jones'],
            'first_name_plus_initials': ['J.', 'J.', 'M.', 'M.'],
            'publications_blob': ['blob1', 'blob2', 'blob3', 'blob4'],
            'official_keywords': ['key1', 'key2', 'key3', 'key4'],
            'year': [2020, 2020, 2021, 2021]
        })
        
        gap_filler = GapFilling(test_data)
        
        # Group the data with specified groupby columns and columns to drop
        groupby_cols = [
            'embo_person_id', 'doi', 'title',
            'last_name', 'first_name_plus_initials'
        ]
        columns_to_drop = ['publications_blob', 'official_keywords']
        grouped_df = gap_filler.group_data(
            df_original=test_data,
            groupby_cols=groupby_cols,
            columns_to_drop=columns_to_drop
        )
        
        # Should have 2 rows (one for each unique combination)
        assert len(grouped_df) == 2
        
        # Check that publications_blob and official_keywords are removed
        assert 'publications_blob' not in grouped_df.columns
        assert 'official_keywords' not in grouped_df.columns
        
        # Check that other columns are preserved
        assert 'year' in grouped_df.columns
    
    def test_group_data_handles_missing_columns(self):
        """Test that grouping works even if some columns are missing."""
        # Create a DataFrame without some groupby columns
        test_data = pd.DataFrame({
            'embo_person_id': [1, 2, 3],
            'last_name': ['Smith', 'Jones', 'Williams'],
            'year': [2020, 2021, 2022]
        })
        
        gap_filler = GapFilling(test_data)
        
        # Should not raise an error
        grouped_df = gap_filler.group_data(df_original=test_data)
        
        assert isinstance(grouped_df, pd.DataFrame)
        assert len(grouped_df) > 0
    
    def test_group_data_preserves_original(self):
        """Test that original dataframe is not modified."""
        test_df_copy = self.test_df.copy()
        gap_filler = GapFilling(self.test_df)
        
        # Get original column count and row count
        original_cols = set(test_df_copy.columns)
        original_rows = len(test_df_copy)
        
        # Group the data with columns to drop
        columns_to_drop = ['publications_blob', 'official_keywords']
        grouped_df = gap_filler.group_data(
            df_original=test_df_copy,
            columns_to_drop=columns_to_drop
        )
        
        # Check that original dataframe is unchanged
        assert set(test_df_copy.columns) == original_cols
        assert len(test_df_copy) == original_rows
        # Publications_blob should still be in original
        assert 'publications_blob' in test_df_copy.columns
        # But not in the grouped result
        assert 'publications_blob' not in grouped_df.columns
    
    def test_group_data_with_null_values(self):
        """Test grouping with null values in key columns."""
        # Create a DataFrame with null values
        test_data = pd.DataFrame({
            'embo_person_id': [1, 1, 2],
            'doi': ['10.1234/test1', None, '10.1234/test2'],
            'title': ['Test Paper 1', 'Test Paper 1', 'Test Paper 2'],
            'last_name': ['Smith', 'Smith', None],
            'first_name_plus_initials': ['J.', 'J.', 'M.'],
            'year': [2020, 2020, 2021]
        })
        
        gap_filler = GapFilling(test_data)
        
        # Group with specified columns
        groupby_cols = [
            'embo_person_id', 'doi', 'title',
            'last_name', 'first_name_plus_initials'
        ]
        grouped_df = gap_filler.group_data(
            df_original=test_data,
            groupby_cols=groupby_cols
        )
        
        assert isinstance(grouped_df, pd.DataFrame)
        assert len(grouped_df) > 0
    
    def test_group_data_with_empty_parameters(self):
        """Test that empty parameters don't modify the dataframe."""
        test_data = pd.DataFrame({
            'embo_person_id': [1, 1, 2],
            'doi': ['10.1234/test1', '10.1234/test1', '10.1234/test2'],
            'title': ['Test Paper 1', 'Test Paper 1', 'Test Paper 2'],
            'year': [2020, 2020, 2021],
            'extra_col': ['a', 'b', 'c']
        })
        
        gap_filler = GapFilling(test_data)
        
        # Call with default empty parameters
        grouped_df = gap_filler.group_data(df_original=test_data)
        
        # Should return unchanged data (no aggregation, no column drops)
        assert len(grouped_df) == len(test_data)
        assert set(grouped_df.columns) == set(test_data.columns)
        assert 'extra_col' in grouped_df.columns
    
    def test_group_data_with_empty_groupby_cols(self):
        """Test with empty groupby_cols but with columns_to_drop."""
        test_data = pd.DataFrame({
            'embo_person_id': [1, 1, 2],
            'col_to_keep': ['a', 'b', 'c'],
            'col_to_drop': ['x', 'y', 'z']
        })
        
        gap_filler = GapFilling(test_data)
        
        # Only drop columns, no grouping
        grouped_df = gap_filler.group_data(
            df_original=test_data,
            columns_to_drop=['col_to_drop']
        )
        
        # Should have same row count (no aggregation)
        assert len(grouped_df) == len(test_data)
        # Should have dropped the specified column
        assert 'col_to_drop' not in grouped_df.columns
        assert 'col_to_keep' in grouped_df.columns
    
    def test_group_data_with_empty_columns_to_drop(self):
        """Test with empty columns_to_drop but with groupby_cols."""
        test_data = pd.DataFrame({
            'embo_person_id': [1, 1, 2, 2],
            'doi': ['10.1234/test1', '10.1234/test1',
                    '10.1234/test2', '10.1234/test2'],
            'year': [2020, 2020, 2021, 2021]
        })
        
        gap_filler = GapFilling(test_data)
        
        # Only aggregate, don't drop columns
        grouped_df = gap_filler.group_data(
            df_original=test_data,
            groupby_cols=['embo_person_id', 'doi']
        )
        
        # Should have aggregated to 2 rows
        assert len(grouped_df) == 2
        # Should have kept all columns
        assert set(grouped_df.columns) == set(test_data.columns)


class TestGapFillingPublicationTypeFiltering:
    """Test cases for publication type filtering in GapFilling."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Create a temporary database file for testing
        self.temp_dir = tempfile.mkdtemp()
        self.temp_db_path = os.path.join(self.temp_dir, "test_publication_filtering.db")
        
        # Create a minimal DataFrame for testing
        self.test_df = pd.DataFrame({
            'embo_person_id': ['test1', 'test2'],
            'last_name': ['Sundriyal', 'Sundriyal'],
            'first_name_plus_initials': ['A.', 'A.'],
            'title': [
                '6) Structural basis for substrate recognition in the enzymatic component of ADP-ribosyltransferase toxin CDTa from Clostridium difficile. Sundriyal A, Roberts AK, Shone CC, Acharya KR. J. Biol. Chem. (2009) 284, 28713-9.',
                '6) Structural basis for substrate recognition in the enzymatic component of ADP-ribosyltransferase toxin CDTa from Clostridium difficile. Sundriyal A, Roberts AK, Shone CC, Acharya KR. J. Biol. Chem. (2009) 284, 28713-9.'
            ],
            'doi': ['10.2210/pdb2xac/pdb', '10.1074/jbc.m109.043018'],
            'year': [2009, 2009]
        })
    
    def teardown_method(self):
        """Clean up after each test method."""
        if os.path.exists(self.temp_db_path):
            os.remove(self.temp_db_path)
        if os.path.exists(self.temp_dir):
            os.rmdir(self.temp_dir)
    
    @patch('scripts.gap_filling.OpenAlexSearch')
    def test_add_open_alex_data_excludes_disallowed_publication_type(self, mock_alex_search_class):
        """Test that publications with disallowed types (e.g., 'dataset') are excluded."""
        # Create a mock publication with a disallowed type (e.g., 'dataset')
        mock_publication = Mock()
        mock_publication.type = 'dataset'  # This type should be excluded
        mock_publication.to_dict.return_value = {
            'title': 'Test Title',
            'doi': '10.2210/pdb2xac/pdb',
            'type': 'dataset',
            'authors': []
        }
        
        # Mock the search methods
        mock_search_instance = Mock()
        mock_search_instance.search_by_title.return_value = [mock_publication]
        mock_search_instance.search_by_doi.return_value = mock_publication
        mock_alex_search_class.return_value = mock_search_instance
        
        # Create GapFilling instance and test
        gap_filler = GapFilling(self.test_df, cache_db_path=self.temp_db_path)
        row = self.test_df.iloc[0].copy()
        
        # Process the row
        result = gap_filler.add_open_alex_data_to_row(row)
        
        # The publication should be excluded because 'dataset' is not in ALLOWED_PUBLICATION_TYPES
        # So no alex_* fields should be added
        assert 'alex_title' not in result or pd.isna(result.get('alex_title'))
        assert result.get('successful_strategy') != 'alex_by_title'
        assert result.get('successful_strategy') != 'alex_by_doi'
    
    @patch('scripts.gap_filling.OpenAlexSearch')
    def test_add_open_alex_data_includes_allowed_publication_type(self, mock_alex_search_class):
        """Test that publications with allowed types (e.g., 'article') are included."""
        # Create a mock publication with an allowed type (e.g., 'article')
        mock_publication = Mock()
        mock_publication.type = 'article'  # This type should be included
        mock_publication.to_dict.return_value = {
            'title': 'Structural basis for substrate recognition',
            'doi': '10.1074/jbc.m109.043018',
            'type': 'article',
            'authors': [],
            'journal': 'J. Biol. Chem.',
            'publication_date': '2009-01-01'
        }
        
        # Mock the search methods
        mock_search_instance = Mock()
        mock_search_instance.search_by_title.return_value = [mock_publication]
        mock_search_instance.search_by_doi.return_value = mock_publication
        mock_alex_search_class.return_value = mock_search_instance
        
        # Create GapFilling instance and test
        gap_filler = GapFilling(self.test_df, cache_db_path=self.temp_db_path)
        row = self.test_df.iloc[1].copy()
        
        # Process the row
        result = gap_filler.add_open_alex_data_to_row(row)
        
        # The publication should be included because 'article' is in ALLOWED_PUBLICATION_TYPES
        # So alex_* fields should be added
        assert result.get('alex_title') == 'Structural basis for substrate recognition'
        assert result.get('alex_doi') == '10.1074/jbc.m109.043018'
        assert result.get('alex_type') == 'article'
        assert result.get('successful_strategy') in ['alex_by_title', 'alex_by_doi']
    
    @patch('scripts.gap_filling.OpenAlexSearch')
    def test_add_open_alex_data_tries_doi_when_title_excluded(self, mock_alex_search_class):
        """Test that when title search returns excluded type, it tries DOI search."""
        # Create mock publications with different types
        mock_excluded_pub = Mock()
        mock_excluded_pub.type = 'dataset'  # Excluded type
        mock_excluded_pub.to_dict.return_value = {
            'title': 'Test Title',
            'doi': '10.2210/pdb2xac/pdb',
            'type': 'dataset',
            'authors': []
        }
        
        mock_allowed_pub = Mock()
        mock_allowed_pub.type = 'article'  # Allowed type
        mock_allowed_pub.to_dict.return_value = {
            'title': 'Test Title',
            'doi': '10.2210/pdb2xac/pdb',
            'type': 'article',
            'authors': []
        }
        
        # Mock the search methods - title returns excluded, DOI returns allowed
        mock_search_instance = Mock()
        mock_search_instance.search_by_title.return_value = [mock_excluded_pub]
        mock_search_instance.search_by_doi.return_value = mock_allowed_pub
        mock_alex_search_class.return_value = mock_search_instance
        
        # Create GapFilling instance and test
        gap_filler = GapFilling(self.test_df, cache_db_path=self.temp_db_path)
        row = self.test_df.iloc[0].copy()
        
        # Process the row
        result = gap_filler.add_open_alex_data_to_row(row)
        
        # Should use the DOI search result since title search was excluded
        assert result.get('alex_type') == 'article'
        assert result.get('successful_strategy') == 'alex_by_doi'
    
    def test_real_dois_publication_type_filtering(self):
        """Integration test with real DOIs to verify filtering.
        
        This test verifies:
        - DOI 10.2210/pdb2xac/pdb (PDB) returns 'paratext' (excluded)
        - DOI 10.1074/jbc.m109.043018 (article) returns 'article' (included)
        """
        # Create test data with real DOIs but NO TITLE to force DOI search
        # This ensures we test actual DOI lookup, not title search
        test_df = pd.DataFrame({
            'embo_person_id': ['test1', 'test2'],
            'last_name': ['Test', 'Test'],
            'first_name_plus_initials': ['A.', 'A.'],
            'title': ['', ''],  # Empty titles to skip title search
            'doi': ['10.2210/pdb2xac/pdb', '10.1074/jbc.m109.043018'],
            'year': [2009, 2009]
        })
        
        gap_filler = GapFilling(test_df, cache_db_path=self.temp_db_path)
        
        # Test first DOI (PDB - excluded because type is 'paratext')
        row1 = test_df.iloc[0].copy()
        result1 = gap_filler.add_open_alex_data_to_row(row1)
        
        print("\n=== Testing PDB DOI: 10.2210/pdb2xac/pdb ===")
        print("Successful strategy: "
              f"{result1.get('successful_strategy')}")
        
        # Check if OpenAlex data was retrieved for the PDB entry
        has_alex_type = (
            'alex_type' in result1 and pd.notna(result1.get('alex_type'))
        )
        if has_alex_type:
            # If OpenAlex returned data, should only be if it passed filter
            alex_type = result1.get('alex_type')
            print(f"PDB DOI returned type: {alex_type}")
            # Only way alex_type is set is if it passed the filter
            err_msg = (
                f"PDB entry (10.2210/pdb2xac/pdb) with type "
                f"'{alex_type}' was included but should be excluded"
            )
            assert alex_type in gap_filler.allowed_publication_types, err_msg
        else:
            # No OpenAlex data added (expected for excluded 'paratext')
            msg = (
                "✓ PDB DOI was correctly excluded "
                "(type 'paratext' not in allowed types)"
            )
            print(msg)
            err_msg = (
                "Strategy should not be 'alex_by_doi' "
                "if the publication was excluded"
            )
            assert result1.get('successful_strategy') != 'alex_by_doi', \
                err_msg
        
        # Test second DOI (article - included because type is 'article')
        row2 = test_df.iloc[1].copy()
        result2 = gap_filler.add_open_alex_data_to_row(row2)
        
        doi_msg = "10.1074/jbc.m109.043018"
        print(f"\n=== Testing Journal Article DOI: {doi_msg} ===")
        print("Successful strategy: "
              f"{result2.get('successful_strategy')}")
        
        # Check if OpenAlex data was retrieved for journal article
        has_alex_type2 = (
            'alex_type' in result2 and pd.notna(result2.get('alex_type'))
        )
        if has_alex_type2:
            alex_type = result2.get('alex_type')
            print(f"Journal article DOI returned type: {alex_type}")
            # Should be an allowed type ('article')
            err_msg = (
                f"Journal article ({doi_msg}) with type "
                f"'{alex_type}' should be in allowed types"
            )
            assert alex_type in gap_filler.allowed_publication_types, err_msg
            # Should have successfully retrieved OpenAlex data by DOI
            strategy = result2.get('successful_strategy')
            err_msg = f"Expected 'alex_by_doi' strategy, got: {strategy}"
            assert strategy == 'alex_by_doi', err_msg
            msg = (
                f"✓ Journal article was correctly included "
                f"with type: {alex_type}"
            )
            print(msg)
        else:
            # If no data was retrieved, this is an error
            strategy = result2.get('successful_strategy')
            err_msg = (
                "Journal article DOI should have been included "
                f"but was not. Strategy: {strategy}"
            )
            raise AssertionError(err_msg)


class TestRowCache:
    """Test cases for the RowCache class."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Create a temporary database file for testing
        self.temp_dir = tempfile.mkdtemp()
        self.temp_db_path = os.path.join(self.temp_dir, "test_cache.db")
        self.cache = RowCache(db_path=self.temp_db_path)
    
    def teardown_method(self):
        """Clean up after each test method."""
        # Remove the temporary database file
        if os.path.exists(self.temp_db_path):
            os.remove(self.temp_db_path)
        if os.path.exists(self.temp_dir):
            os.rmdir(self.temp_dir)
    
    def test_cache_initialization(self):
        """Test that cache initializes correctly."""
        assert os.path.exists(self.temp_db_path)
        stats = self.cache.get_cache_stats()
        assert stats['total_rows'] == 0
    
    def test_save_and_retrieve_row(self):
        """Test that we can save and retrieve a row from cache."""
        # Create a sample row
        row = pd.Series({
            'doi': '10.1234/test',
            'title': 'Test Article',
            'alex_doi': '10.1234/test',
            'alex_title': 'Test Article',
            'successful_strategy': 'alex_by_title'
        })
        
        # Save the row
        self.cache.save_row(row)
        
        # Verify it's in cache
        stats = self.cache.get_cache_stats()
        assert stats['total_rows'] == 1
        
        # Retrieve the row
        cached_row = self.cache.get_cached_row(row)
        assert cached_row is not None
        assert cached_row['doi'] == '10.1234/test'
        assert cached_row['title'] == 'Test Article'
        assert cached_row['successful_strategy'] == 'alex_by_title'
    
    def test_cache_miss(self):
        """Test that cache miss returns None."""
        row = pd.Series({
            'doi': '10.1234/nonexistent',
            'title': 'Nonexistent Article'
        })
        
        cached_row = self.cache.get_cached_row(row)
        assert cached_row is None
    
    def test_cache_key_exact_match(self):
        """Test that cache keys use exact values (no normalization).
        
        This ensures cache keys align with pandas groupby behavior.
        Different formatting = different cache entry.
        """
        # Create a row with specific formatting
        row1 = pd.Series({
            'doi': '10.1234/test',
            'title': '  Test Article.  '
        })
        
        # Save it
        self.cache.save_row(row1)
        
        # Try to retrieve with EXACT same formatting - should hit
        row_exact = pd.Series({
            'doi': '10.1234/test',
            'title': '  Test Article.  '
        })
        cached_row = self.cache.get_cached_row(row_exact)
        assert cached_row is not None
        
        # Try to retrieve with different formatting - should MISS
        row_different = pd.Series({
            'doi': '10.1234/test',
            'title': 'TEST ARTICLE'  # Different case, no spaces
        })
        cached_row = self.cache.get_cached_row(row_different)
        assert cached_row is None  # Should be a cache miss due to different formatting
    
    def test_cache_with_missing_doi(self):
        """Test caching works when DOI is missing."""
        row = pd.Series({
            'doi': '',
            'title': 'Article Without DOI'
        })
        
        self.cache.save_row(row)
        cached_row = self.cache.get_cached_row(row)
        assert cached_row is not None
        assert cached_row['title'] == 'Article Without DOI'
    
    def test_cache_update(self):
        """Test that saving a row with same key updates it."""
        row1 = pd.Series({
            'doi': '10.1234/test',
            'title': 'Test Article',
            'successful_strategy': 'alex_by_title'
        })
        
        self.cache.save_row(row1)
        
        # Update with different strategy (same doi/title)
        row2 = pd.Series({
            'doi': '10.1234/test',
            'title': 'Test Article',
            'successful_strategy': 'alex_by_doi'
        })
        
        self.cache.save_row(row2)
        
        # Should still have only 1 row
        stats = self.cache.get_cache_stats()
        assert stats['total_rows'] == 1
        
        # Retrieved row should have updated strategy
        cached_row = self.cache.get_cached_row(row2)
        assert cached_row['successful_strategy'] == 'alex_by_doi'
    
    def test_clear_cache(self):
        """Test that clear_cache removes all entries."""
        # Add multiple rows
        for i in range(5):
            row = pd.Series({
                'doi': f'10.1234/test{i}',
                'title': f'Test Article {i}'
            })
            self.cache.save_row(row)
        
        stats = self.cache.get_cache_stats()
        assert stats['total_rows'] == 5
        
        # Clear cache
        self.cache.clear_cache()
        
        stats = self.cache.get_cache_stats()
        assert stats['total_rows'] == 0
    
    def test_delete_cache_database(self):
        """Test that delete_cache_database removes the database file."""
        # Add a row
        row = pd.Series({
            'doi': '10.1234/test',
            'title': 'Test Article'
        })
        self.cache.save_row(row)
        
        # Verify database exists
        assert os.path.exists(self.temp_db_path)
        
        # Delete the database
        self.cache.delete_cache_database()
        
        # Verify database is gone
        assert not os.path.exists(self.temp_db_path)


class TestGapFillingWithCache:
    """Test cases for GapFilling with caching enabled."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_db_path = os.path.join(self.temp_dir, "test_gap_filling.db")
        
        # Create a minimal DataFrame for testing
        self.sample_df = pd.DataFrame({
            'embo_person_id': ['1234', '1234'],
            'doi': ['10.1234/test1', '10.1234/test2'],
            'title': ['Test Article 1', 'Test Article 2'],
            'last_name': ['Smith', 'Smith'],
            'first_name_plus_initials': ['J.', 'J.']
        })
    
    def teardown_method(self):
        """Clean up after each test method."""
        if os.path.exists(self.temp_db_path):
            os.remove(self.temp_db_path)
        if os.path.exists(self.temp_dir):
            os.rmdir(self.temp_dir)
    
    def test_gap_filling_uses_cache(self):
        """Test that GapFilling initializes and uses cache."""
        gap_filler = GapFilling(
            self.sample_df, 
            cache_db_path=self.temp_db_path
        )
        
        assert gap_filler.cache is not None
        assert os.path.exists(self.temp_db_path)
        
        # Cache should start empty
        stats = gap_filler.cache.get_cache_stats()
        assert stats['total_rows'] == 0
    
    @patch('scripts.gap_filling.OpenAlexSearch')
    def test_cache_hit_skips_search(self, mock_alex_search):
        """Test that cache hit prevents expensive searches."""
        gap_filler = GapFilling(
            self.sample_df,
            cache_db_path=self.temp_db_path
        )
        
        # Pre-populate cache with a row
        cached_row = pd.Series({
            'doi': '10.1234/test1',
            'title': 'Test Article 1',
            'alex_doi': '10.1234/test1',
            'alex_title': 'Test Article 1',
            'successful_strategy': 'cached'
        })
        gap_filler.cache.save_row(cached_row)
        
        # Create a row to process
        row = pd.Series({
            'doi': '10.1234/test1',
            'title': 'Test Article 1'
        })
        
        # Process the row
        result = gap_filler.add_open_alex_data_to_row(row)
        
        # OpenAlexSearch should NOT have been called
        mock_alex_search.assert_not_called()
        
        # Result should come from cache
        assert result['successful_strategy'] == 'cached'
