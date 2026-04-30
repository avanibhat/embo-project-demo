import pandas as pd
from typing import Optional
from lib.extraction import PublicationExtractor
from lib.validation import check_for_title_hallucination


class DataExtraction:
    """
    A simple class to explore and analyze publication data quality.
    Uses PublicationExtractor to parse data and provides methods to save and 
    analyze results.
    """
    
    def __init__(
        self,
        df: pd.DataFrame,
        validate_embo_person_id: bool = True,
        convert_to_str: bool = True
    ):
        """
        Initialize DataExtraction.
        
        Args:
            df: Source DataFrame with publication data
            validate_embo_person_id: Whether to validate embo_person_id 
                uniqueness
            convert_to_str: Whether to convert all columns to strings
        """
        self.source_df = df
        self.convert_to_str = convert_to_str

        if self.convert_to_str:
            self._convert_columns_to_strings()

        assert self.source_df is not None and not self.source_df.empty, "Source DataFrame is not loaded or empty"
        self.publications_df = None
        self.extractor = PublicationExtractor()
        self.merged_df = None
        
        # Validate embo_person_id uniqueness if requested
        if validate_embo_person_id:
            from lib.load_data import DataLoader
            loader = DataLoader()
            loader.validate_embo_person_id_uniqueness(self.source_df)

    def _convert_columns_to_strings(
        self, df: Optional[pd.DataFrame] = None
    ) -> None:
        """
        Convert all DataFrame columns to strings, preserving integer
        formatting (no decimals for whole numbers).

        Args:
            df: DataFrame to convert. If None, converts self.source_df
        """
        target_df = df if df is not None else self.source_df

        for col in target_df.columns:
            target_df[col] = target_df[col].apply(
                lambda x: (
                    str(int(x))
                    if pd.notna(x) and isinstance(x, (int, float))
                    and float(x).is_integer()
                    else str(x) if pd.notna(x)
                    else x
                )
            )
    
    def extract_and_save_publications(
        self, output_path: str
    ) -> pd.DataFrame:
        """
        Extract publications from a DataFrame and save results to CSV.
        
        Args:
            output_path: Path where to save the CSV file
            
        Returns:
            DataFrame with extracted publications merged with original data
        """
        print("Extracting publications from DataFrame")
        self.publications_df = self.extractor.extract_publications_from_dataframe(self.source_df)
        if self.convert_to_str:
            self._convert_columns_to_strings(self.publications_df)
        self.merge_publications_with_source()
        self.save_publications_to_json(output_path)
        
    def save_publications_to_json(self, json_path: str) -> None:
        """
        Save the publications DataFrame to a JSON file.
        
        Args:
            json_path: Path where to save the JSON file
        """
        self.publications_df.to_json(json_path, orient='records')
        print(f"Results saved to: {json_path}")
    
    def merge_publications_with_source(self) -> pd.DataFrame:
        """
        Merge the publications DataFrame with the source DataFrame.
        Uses original_row_id to link back to the source DataFrame index.
        """
        # Ensure original_row_id is integer type to match the index
        publications_df_copy = self.publications_df.copy()
        publications_df_copy['original_row_id'] = publications_df_copy['original_row_id'].astype(int)
        
        # Drop columns that overlap with source_df to avoid _x, _y suffixes
        # Keep only publication-specific columns and the merge key
        overlap_cols = [col for col in publications_df_copy.columns 
                       if col in self.source_df.columns and col != 'original_row_id']
        publications_df_copy = publications_df_copy.drop(columns=overlap_cols)
        
        self.merged_df = publications_df_copy.merge(
            self.source_df,
            left_on='original_row_id',
            right_index=True,
            how='left'
        )
    
    def load_publications_from_json(self, json_path: str) -> pd.DataFrame:
        """
        Load publications from a JSON file.
        """
        self.publications_df = pd.read_json(json_path)
        if self.convert_to_str:
            self._convert_columns_to_strings(self.publications_df)
        self.merge_publications_with_source()
    
    def extraction_quality_report(self) -> dict:
        """
        Analyze the quality of parsed publication data from a publications DataFrame.
        
        Returns:
            Dictionary with quality metrics
        """
        # Calculate metrics from publications data
        assert self.publications_df is not None, (
            "Publications DataFrame is not loaded; "
            "run extract_and_save_publications first or "
            "load_publications_from_csv first"
        )

        total_publications = len(self.merged_df)
        # unique author in the source df
        total_unique_authors_in_source = len(self.source_df)
        
        # unique author in the publications df (only those with actual 
        # publications)
        authors_with_publications = self.merged_df[
            self.merged_df['raw_text'].notna() & 
            (self.merged_df['raw_text'] != '')
        ]['original_row_id'].nunique()
        
        # Total unique authors in publications df (including those with no 
        # publications due to left join)
        total_unique_authors_in_publications = self.merged_df['original_row_id'].nunique()
        
        # empty rows in the source_df
        empty_rows_in_source = self.source_df[
            self.source_df['publications_blob'].isna() | 
            (self.source_df['publications_blob'] == '')
        ].shape[0]
        # row in source_df where publications blob is empty
        empty_publications_in_source_df = self.source_df[
            self.source_df['publications_blob'].isna() | 
            (self.source_df['publications_blob'] == '')
        ]
        
        # Authors missing titles
        authors_with_missing_titles = self.merged_df[
            self.merged_df['title'].isna() | (self.merged_df['title'] == '')
        ]['original_row_id'].nunique()
        
        # Authors missing DOIs
        authors_with_missing_dois = self.merged_df[
            self.merged_df['doi']. isna() | (self.merged_df['doi'] == '')
        ]['original_row_id'].nunique()
        
        # Authors with missing both title and DOI
        authors_with_missing_both_title_and_doi = self.merged_df[
            (self.merged_df['title'].isna() | (self.merged_df['title'] == '')) &
            (self.merged_df['doi']. isna() | (self.merged_df['doi'] == ''))
        ]['original_row_id'].nunique()
        
        # Check for hallucinated titles
        titles_not_in_publications_blob, titles_not_found_list = check_for_title_hallucination(self.merged_df)
        
        # Compile results
        results = {
            'total_publications_extracted': total_publications,
            'total_unique_authors': total_unique_authors_in_publications,
            'authors_with_missing_titles': authors_with_missing_titles,
            'authors_with_missing_dois': authors_with_missing_dois,
            'authors_with_missing_both_title_and_doi': authors_with_missing_both_title_and_doi,
            'empty_rows_in_source': empty_rows_in_source,
            'empty_publications_in_source_df': empty_publications_in_source_df,
            'titles_not_in_publications_blob': titles_not_in_publications_blob,
            'titles_not_found_details': titles_not_found_list
        }
        
        # Display results in a nice formatted report
        print("\n" + "="*60)
        print("📊 PUBLICATION DATA QUALITY REPORT")
        print("="*60)
        
        print(f"\n📋 SOURCE DATA:")
        print(f"   • Empty rows in source: {empty_rows_in_source:,}")
        
        print(f"\n📈 EXTRACTION SUMMARY:")
        print(f"   • Total publications extracted: {total_publications:,}")
        print(f"   • Total unique authors in source: "
              f"{total_unique_authors_in_source:,}")
        authors_with_pubs_msg = f"   • Total unique authors with publications: {authors_with_publications:,}"
        print(authors_with_pubs_msg)
        if authors_with_publications == total_unique_authors_in_source:
            print("   • ✅ all authors in source have publications")
        else:
            missing_authors = total_unique_authors_in_source - authors_with_publications
            print(f"   • ❌ {missing_authors} authors in source have no "
                  f"publications")
        
        print(f"\n⚠️  DATA QUALITY ISSUES:")
        print(f"   • Authors with missing titles: {authors_with_missing_titles:,}")
        print(f"   • Authors with missing DOIs: {authors_with_missing_dois:,}")
        print(f"   • Authors missing both title and DOI: {authors_with_missing_both_title_and_doi:,}")
        
        # Calculate percentages for better insights
        if total_unique_authors_in_publications > 0:
            missing_titles_pct = (authors_with_missing_titles / total_unique_authors_in_publications) * 100
            missing_dois_pct = (authors_with_missing_dois / total_unique_authors_in_publications) * 100
            missing_both_pct = (authors_with_missing_both_title_and_doi / total_unique_authors_in_publications) * 100
            
            print(f"\n📊 QUALITY METRICS:")
            print(f"   • Authors with missing titles: {missing_titles_pct:.1f}%")
            print(f"   • Authors with missing DOIs: {missing_dois_pct:.1f}%")
            print(f"   • Authors missing both: {missing_both_pct:.1f}%")
        
        print(f"\n📋 TITLES NOT IN PUBLICATIONS BLOB:")
        print(f"   • Titles not in publications blob: {titles_not_in_publications_blob:,}")
        # show the percentage of the publications where the title is not in the initial data
        titles_not_in_publications_blob_pct = (titles_not_in_publications_blob / total_publications) * 100
        print(f"   • Titles not in publications blob: {titles_not_in_publications_blob_pct:.1f}%")
        
        if titles_not_found_list:
            print(f"   • Details of titles not found:")
            for i, item in enumerate(titles_not_found_list[:5], 1):  # Show first 5
                print(f"     {item['original_row_id']}. {item['last_name']}, {item['embo_person_id']}: {item['title'][:80]}...")
            if len(titles_not_found_list) > 5:
                print(f"     ... and {len(titles_not_found_list) - 5} more")
        
        print("\n" + "="*60)
        return results
