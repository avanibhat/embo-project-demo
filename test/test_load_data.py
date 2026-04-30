import pandas as pd
import unittest
from lib.load_data import DataLoader


class TestDataLoader(unittest.TestCase):
    """Test cases for the DataLoader class."""
    
    def test_data_loader_initialization(self):
        """Test DataLoader initialization with default column mapping."""
        loader = DataLoader()
        assert loader.column_mapping is not None
        assert len(loader.column_mapping) > 0
        
        # Test with custom column mapping
        mapping = {'Name': 'full_name', 'Email': 'email'}
        loader = DataLoader(column_mapping=mapping)
        assert loader.column_mapping == mapping
    
    def test_load_without_filter(self):
        """Test loading data without filter."""
        loader = DataLoader()
        
        # Test with the test file (disable validation due to duplicates)
        df = loader.load('test/data/test-membership-file.xlsx',
                        validate_uniqueness=False)
        
        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        assert 'embo_person_id' in df.columns
        assert 'last_name' in df.columns
        assert 'first_name_plus_initials' in df.columns
        assert 'publications_blob' in df.columns
    
    def test_load_with_filter(self):
        """Test loading data with filter."""
        loader = DataLoader()
        
        # Test filtering by ID (use ID that appears once)
        filter_dict = {"embo_person_id": 1356}
        df = loader.load('test/data/test-membership-file.xlsx', filter_dict,
                        validate_uniqueness=False)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert df.iloc[0]['embo_person_id'] == 1356
        
        # Test filtering by last name (use name that appears once)
        filter_dict = {"last_name": "Volarevic"}
        df = loader.load('test/data/test-membership-file.xlsx', filter_dict,
                        validate_uniqueness=False)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert df.iloc[0]['last_name'] == "Volarevic"
    
    def test_load_with_multiple_filters(self):
        """Test loading data with multiple filters."""
        loader = DataLoader()
        
        # Test filtering by multiple criteria
        filter_dict = {
            "embo_person_id": 1356,
            "last_name": "Volarevic"
        }
        df = loader.load('test/data/test-membership-file.xlsx', filter_dict,
                        validate_uniqueness=False)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert df.iloc[0]['embo_person_id'] == 1356
        assert df.iloc[0]['last_name'] == "Volarevic"
    
    def test_load_with_nonexistent_filter(self):
        """Test loading data with filter that returns no results."""
        loader = DataLoader()
        
        # Test filtering by non-existent value
        filter_dict = {"embo_person_id": 99999}
        df = loader.load('test/data/test-membership-file.xlsx', filter_dict)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
    
    def test_column_mapping_application(self):
        """Test that column mapping is correctly applied."""
        loader = DataLoader()
        
        df = loader.load('test/data/test-membership-file.xlsx',
                        validate_uniqueness=False)
        
        # Check that original column names are not present
        assert "_kpln__ID" not in df.columns
        assert "elc_joi_PSUB__Person#Candidate::PS_LastName" not in df.columns
        
        # Check that new column names are present
        assert "embo_person_id" in df.columns
        assert "last_name" in df.columns
        assert "first_name_plus_initials" in df.columns
        assert "publications_blob" in df.columns
    
    def test_embo_person_id_uniqueness_validation(self):
        """Test embo_person_id uniqueness validation."""
        loader = DataLoader()
        
        # Test with valid data (unique embo_person_ids)
        valid_data = {
            'embo_person_id': ['1', '2', '3'],
            'last_name': ['Author1', 'Author2', 'Author3'],
            'publications_blob': ['pub1', 'pub2', 'pub3']
        }
        df_valid = pd.DataFrame(valid_data)
        
        # Should not raise any exception
        assert loader.validate_embo_person_id_uniqueness(df_valid) is True
        
        # Test with duplicate embo_person_ids
        duplicate_data = {
            'embo_person_id': ['1', '1', '3'],
            'last_name': ['Author1', 'Author2', 'Author3'],
            'publications_blob': ['pub1', 'pub2', 'pub3']
        }
        df_duplicate = pd.DataFrame(duplicate_data)
        
        with self.assertRaises(ValueError) as context:
            loader.validate_embo_person_id_uniqueness(df_duplicate)
        
        self.assertIn("embo_person_id is not unique", str(context.exception))
        
        # Test with missing embo_person_id column
        missing_data = {
            'last_name': ['Author1', 'Author2', 'Author3'],
            'publications_blob': ['pub1', 'pub2', 'pub3']
        }
        df_missing = pd.DataFrame(missing_data)
        
        with self.assertRaises(ValueError) as context:
            loader.validate_embo_person_id_uniqueness(df_missing)
        
        self.assertIn("embo_person_id column is missing", str(context.exception))
    
    def test_load_with_validation_enabled(self):
        """Test loading data with embo_person_id validation enabled."""
        loader = DataLoader()
        
        # Test with data that has duplicates (should raise exception)
        with self.assertRaises(ValueError) as context:
            df = loader.load(
                'test/data/test-membership-file.xlsx', 
                validate_uniqueness=True
            )
        
        # Verify the error message mentions duplicates
        self.assertIn("embo_person_id is not unique", str(context.exception))
    
    def test_load_with_validation_disabled(self):
        """Test loading data with embo_person_id validation disabled."""
        loader = DataLoader()
        
        # Test with validation disabled (should not raise exception even if 
        # duplicates exist)
        df = loader.load(
            'test/data/test-membership-file.xlsx', 
            validate_uniqueness=False
        )
        
        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        assert 'embo_person_id' in df.columns
    
    def test_load_with_list_filter_single_value(self):
        """Test loading data with a list filter containing a single value."""
        loader = DataLoader()
        
        # Test filtering by a list with one value (should work like single value)
        filter_dict = {"embo_person_id": [1356]}
        df = loader.load('test/data/test-membership-file.xlsx', filter_dict,
                        validate_uniqueness=False)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert df.iloc[0]['embo_person_id'] == 1356
    
    def test_load_with_list_filter_multiple_values(self):
        """Test loading data with a list filter containing multiple values."""
        loader = DataLoader()
        
        # Test filtering by a list with multiple values (using IDs that appear once)
        filter_dict = {"embo_person_id": [1356, 1164]}
        df = loader.load('test/data/test-membership-file.xlsx', filter_dict,
                        validate_uniqueness=False)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert set(df['embo_person_id'].tolist()) == {1356, 1164}
    
    def test_load_with_list_filter_string_values(self):
        """Test loading data with a list filter for string column."""
        loader = DataLoader()
        
        # Test filtering by a list of string values
        filter_dict = {"last_name": ["Volarevic", "Vousden"]}
        df = loader.load('test/data/test-membership-file.xlsx', filter_dict,
                        validate_uniqueness=False)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert set(df['last_name'].tolist()) == {"Volarevic", "Vousden"}
    
    def test_load_with_mixed_filters(self):
        """Test loading data with mixed single and list filters."""
        loader = DataLoader()
        
        # Test that mixed filters work correctly with AND logic
        filter_dict = {
            "embo_person_id": [1356, 1164],
            "last_name": "Volarevic"  # Single value filter
        }
        df = loader.load('test/data/test-membership-file.xlsx', filter_dict,
                        validate_uniqueness=False)
        
        assert isinstance(df, pd.DataFrame)
        # Should only get rows that match BOTH conditions (AND logic)
        # i.e., embo_person_id in [1356, 1164] AND last_name == "Volarevic"
        if len(df) > 0:
            assert all(df['embo_person_id'].isin([1356, 1164]))
            assert all(df['last_name'] == "Volarevic")
    
    def test_load_with_empty_list_filter(self):
        """Test loading data with an empty list filter."""
        loader = DataLoader()
        
        # Test filtering with empty list (should return no results)
        filter_dict = {"embo_person_id": []}
        df = loader.load('test/data/test-membership-file.xlsx', filter_dict)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
    
    def test_load_with_list_filter_nonexistent_values(self):
        """Test loading data with a list filter containing nonexistent values."""
        loader = DataLoader()
        
        # Test filtering with list of nonexistent values
        filter_dict = {"embo_person_id": [99999, 88888]}
        df = loader.load('test/data/test-membership-file.xlsx', filter_dict)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
    
    def test_load_with_list_filter_partial_match(self):
        """Test loading data with a list filter where only some values exist."""
        loader = DataLoader()
        
        # Test filtering with list where only some values exist
        filter_dict = {"embo_person_id": [1356, 99999]}
        df = loader.load('test/data/test-membership-file.xlsx', filter_dict,
                        validate_uniqueness=False)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert df.iloc[0]['embo_person_id'] == 1356