import pandas as pd
from typing import Dict, Optional, Union, List
from lib.config import COLUMN_MAPPING


class DataLoader:
    def __init__(self, column_mapping: Dict[str, str] = COLUMN_MAPPING):
        self.column_mapping = column_mapping

    def validate_embo_person_id_uniqueness(self, df: pd.DataFrame) -> bool:
        """
        Validate that embo_person_id is unique in the DataFrame.

        Args:
            df: DataFrame to validate

        Returns:
            True if embo_person_id is unique, False otherwise

        Raises:
            ValueError: If embo_person_id column is missing or has
                duplicates
        """
        if 'embo_person_id' not in df.columns:
            raise ValueError(
                "embo_person_id column is missing from the DataFrame"
            )

        # Check for duplicates
        duplicates = df['embo_person_id'].duplicated()
        if duplicates.any():
            duplicate_ids = df.loc[duplicates, 'embo_person_id'].unique()
            duplicate_count = len(duplicate_ids)
            duplicate_sample = duplicate_ids[:5]
            ellipsis = '...' if duplicate_count > 5 else ''
            raise ValueError(
                f"embo_person_id is not unique. Found {duplicate_count} "
                f"duplicate IDs: {duplicate_sample}{ellipsis}"
            )

        return True

    def load(
        self,
        file_path: str,
        filter_dict: Optional[Dict[str, Union[object, List]]] = None,
        validate_uniqueness: bool = True
    ) -> pd.DataFrame:
        """
        Load and filter data from an Excel file.

        Args:
            file_path: Path to the Excel file
            filter_dict: Dictionary of column filters. Values can be:
                - A single value for exact match
                - A list of values for matching any value in the list
            validate_uniqueness: Whether to validate embo_person_id
                uniqueness

        Returns:
            Filtered DataFrame

        Examples:
            # Single value filter
            loader.load('data.xlsx',
                       filter_dict={'election_type': 'Members'})

            # Multiple values filter
            loader.load('data.xlsx',
                       filter_dict={'election_type':
                                   ['Members', 'Associate Members']})

            # Mixed filters
            loader.load('data.xlsx', filter_dict={
                'election_type': ['Members', 'Associate Members'],
                'year': 2024
            })
        """
        # Load Excel file
        df = pd.read_excel(file_path)

        # Select only the columns that are keys in the mapping
        selected_columns = list(self.column_mapping.keys())
        df_selected = df[selected_columns]

        # Rename columns using the mapping
        df_renamed = df_selected.rename(columns=self.column_mapping)

        # Filter out rows with empty source_row_id
        df_renamed = df_renamed[df_renamed['source_row_id'].notna()]

        # Apply filter if provided (using renamed column names)
        if filter_dict:
            for column, value in filter_dict.items():
                if isinstance(value, list):
                    # Filter for multiple values using isin
                    df_renamed = df_renamed[df_renamed[column].isin(value)]
                else:
                    # Filter for single value using equality
                    df_renamed = df_renamed[df_renamed[column] == value]

        # Validate embo_person_id uniqueness if requested
        if validate_uniqueness:
            self.validate_embo_person_id_uniqueness(df_renamed)

        return df_renamed
