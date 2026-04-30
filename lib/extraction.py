import pandas as pd
from typing import Dict
from tqdm import tqdm

from lib.load_data import DataLoader
from lib.ai_tools import SimpleAIParser
from lib.config import COLUMN_MAPPING


class PublicationExtractor:
    """
    A simple class that takes a pandas DataFrame, extracts specified columns,
    and processes the 'publications_blob' column to extract publications 
    using AI. Returns a pandas DataFrame with one row per publication.
    """
    
    def __init__(self, column_mapping: Dict[str, str] = COLUMN_MAPPING):
        """
        Initialize the PublicationExtractor.
        
        Args:
            column_mapping: Dictionary mapping Excel column names to new names.
                          If None, uses the default from config.
        """
        self.column_mapping = column_mapping
        self.data_loader = DataLoader(self.column_mapping)
        self.ai_parser = SimpleAIParser()
    
    def extract_publications_from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract publications from a DataFrame that contains a 
        'publications_blob' column.
        
        Args:
            df: DataFrame with data including 'publications_blob' column
            
        Returns:
            DataFrame with one row per publication, including original row data
        """
        # Initialize list to store all publications
        all_publications = []
        
        # Process each row with progress bar
        for idx, row in tqdm(df.iterrows(), 
                             total=len(df),
                             desc="Processing publications"):
            publications_blob = row.get('publications_blob', '')
            
            # Skip if no publications
            if pd.isna(publications_blob) or not str(publications_blob).strip():
                continue
            
            # Extract publications using AI with row_id for error tracking
            publications = self.ai_parser.parse_publications_with_ai(
                str(publications_blob), 
                row_id=idx
            )
            
            # Add each publication to the list with original row data
            for pub in publications:
                publication_row = {
                    # Essential identifiers for joining back to original data
                    'original_row_id': idx,
                    'embo_person_id': row.get('embo_person_id'),
                    
                    # Publication data
                    'title': pub.get('title'),
                    'authors': '; '.join(pub.get('authors', [])),
                    'year': pub.get('year'),
                    'journal': pub.get('journal'),
                    'doi': pub.get('doi'),
                    'raw_text': pub.get('raw_text')
                }
                all_publications.append(publication_row)
        
        # Convert to DataFrame
        result_df = pd.DataFrame(all_publications)
        
        return result_df
    
    def extract_publications(self, file_path: str) -> pd.DataFrame:
        """
        Load Excel file and extract publications from the 'publications_blob' column.
        This method is kept for backward compatibility.
        
        Args:
            file_path: Path to the Excel file
            
        Returns:
            DataFrame with one row per publication, including original row data
        """
        # Load the data
        df = self.data_loader.load(file_path)
        
        # Extract publications from the loaded DataFrame
        return self.extract_publications_from_dataframe(df)
    