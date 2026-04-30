import pandas as pd
from tqdm import tqdm
from lib.alex import OpenAlexSearch
from lib.google import GoogleSearcher
from lib.ai_tools import SimpleAgenticSearch
from lib.validation import check_doi, check_title
from lib import setup_logging
from lib.config import ALLOWED_PUBLICATION_TYPES
import sqlite3
import json
import hashlib
from pathlib import Path

logger = setup_logging(__name__)


class RowCache:
    """
    A persistent cache for processed rows using SQLite database.
    Stores each processed row to enable resumable gap-filling operations.
    """
    
    def __init__(self, db_path: str = "db/gap_filling_cache.db"):
        """
        Initialize the database cache.
        
        Args:
            db_path: Path to the SQLite database file
        """
        self.db_path = db_path
        
        # Create db directory if it doesn't exist
        db_dir = Path(db_path).parent
        db_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize database
        self._init_db()
        logger.info(f"Initialized cache database at: {self.db_path}")
    
    def _init_db(self):
        """Create the cache table if it doesn't exist."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS row_cache (
                    cache_key TEXT PRIMARY KEY,
                    embo_person_id TEXT,
                    doi TEXT,
                    title TEXT,
                    row_data TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Create indices for faster lookups and inspection
            conn.execute("CREATE INDEX IF NOT EXISTS idx_embo_person_id ON row_cache(embo_person_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_doi ON row_cache(doi)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_title ON row_cache(title)")
            conn.commit()
    
    def _generate_cache_key(self, row: pd.Series) -> str:
        """
        Generate a unique cache key for a row based on the aggregation columns.
        Uses the same columns that uniquely identify a publication in the 
        aggregated DataFrame: embo_person_id, doi, title, last_name, 
        first_name_plus_initials.
        
        IMPORTANT: Values are used AS-IS without normalization to match the
        groupby behavior. This ensures cache keys align with DataFrame rows.
        
        Args:
            row: pandas.Series containing the row data
            
        Returns:
            str: SHA256 hash of the unique identifiers
        """
        # Extract key columns AS-IS (no normalization to match groupby behavior)
        embo_person_id = row.get('embo_person_id', '')
        embo_person_id = str(embo_person_id) if pd.notna(embo_person_id) else ''
        
        doi = row.get('doi', '')
        doi = str(doi) if pd.notna(doi) else ''
        
        title = row.get('title', '')
        title = str(title) if pd.notna(title) else ''
        
        last_name = row.get('last_name', '')
        last_name = str(last_name) if pd.notna(last_name) else ''
        
        first_name = row.get('first_name_plus_initials', '')
        first_name = str(first_name) if pd.notna(first_name) else ''
        
        # Combine all fields for unique key (matches aggregation groupby)
        # No lowercasing or stripping - use values exactly as they appear
        key_string = f"{embo_person_id}|||{doi}|||{title}|||{last_name}|||{first_name}"
        return hashlib.sha256(key_string.encode()).hexdigest()
    
    def get_cached_row(self, row: pd.Series) -> pd.Series | None:
        """
        Retrieve a cached row if it exists.
        
        Args:
            row: pandas.Series containing the row identifiers
            
        Returns:
            pd.Series: Cached row data, or None if not found
        """
        cache_key = self._generate_cache_key(row)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT row_data FROM row_cache WHERE cache_key = ?",
                (cache_key,)
            )
            result = cursor.fetchone()
            
            if result:
                # Deserialize the row data
                row_dict = json.loads(result[0])
                cached_row = pd.Series(row_dict)
                logger.info(f"Cache HIT for key: {cache_key[:16]}...")
                return cached_row
            else:
                logger.debug(f"Cache MISS for key: {cache_key[:16]}...")
                return None
    
    def save_row(self, row: pd.Series):
        """
        Save a processed row to the cache.
        
        Args:
            row: pandas.Series containing the processed row data
        """
        cache_key = self._generate_cache_key(row)
        
        # Extract key fields for database columns (for easier inspection)
        embo_person_id = str(row.get('embo_person_id', ''))
        
        doi = row.get('doi', '')
        doi = str(doi) if pd.notna(doi) and doi != '' else ''
        
        title = row.get('title', '')
        title = str(title) if pd.notna(title) and title != '' else ''
        
        # Convert row to JSON, handling special types
        row_dict = row.to_dict()
        
        # Convert any non-serializable types
        for key, value in row_dict.items():
            # Handle pandas NA types and None
            try:
                if value is None or (isinstance(value, (int, float, str)) and pd.isna(value)):
                    row_dict[key] = None
                elif isinstance(value, (list, dict)):
                    # Keep lists and dicts as-is for JSON
                    pass
                else:
                    # Convert everything else to string to ensure JSON serialization
                    row_dict[key] = str(value)
            except (ValueError, TypeError):
                # If pd.isna() fails (e.g., for arrays), convert to string
                row_dict[key] = str(value)
        
        row_json = json.dumps(row_dict)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO row_cache (cache_key, embo_person_id, doi, title, row_data)
                VALUES (?, ?, ?, ?, ?)
            """, (cache_key, embo_person_id, doi, title, row_json))
            conn.commit()
            logger.debug(f"Saved row to cache: {cache_key[:16]}...")
    
    def get_cache_stats(self) -> dict:
        """
        Get statistics about the cache.
        
        Returns:
            dict: Cache statistics including total rows and creation time range
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT 
                    COUNT(*) as total_rows,
                    MIN(created_at) as first_cached,
                    MAX(created_at) as last_cached
                FROM row_cache
            """)
            result = cursor.fetchone()
            
            return {
                'total_rows': result[0],
                'first_cached': result[1],
                'last_cached': result[2]
            }
    
    def clear_cache(self):
        """
        Clear all cached rows but keep the database structure.
        Use this to reset the cache while keeping the database file.
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM row_cache")
            conn.commit()
            logger.warning("Cache cleared! All rows removed.")
    
    def delete_cache_database(self):
        """
        Completely delete the cache database file from disk.
        Use this for a complete reset or to free up disk space.
        
        Note: After calling this, the database will be recreated on the next
        cache operation.
        """
        import os
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
            logger.warning(f"Cache database deleted: {self.db_path}")
        else:
            logger.info(f"Cache database does not exist: {self.db_path}")


class AuthorIdFinder:
    
    def __init__(self, source_df: pd.DataFrame):
        self.source_df = source_df
        self.by_embo_person_id = self.source_df.groupby('embo_person_id').first()

    def author_intersection(self, last_name, first_name, publications):
        """
        Find author IDs that appear in both name search results and publication data.
        
        This implements the first strategy: search OpenAlex by author name to get
        candidate author_ids, then find the intersection with author_ids from
        the retrieved publications.
        
        Args:
            last_name: Author's last name
            first_name: Author's first name/initials
            publications: DataFrame containing publications for this person
            
        Returns:
            list: Common author IDs found in both searches
        """
    
        # Search for authors by name
        try:
            alex_search = OpenAlexSearch()
            authors_from_search_by_name = alex_search.search_by_author_name(last_name, first_name)
            author_ids_from_search_by_name = [
                author.openalex_author_id 
                for author in authors_from_search_by_name
                if author.openalex_author_id
            ]
        except Exception as e:
            logger.error(f"Error searching OpenAlex for author name: {last_name} {first_name}: {e}")
            return []

        # collect all authors from the publications
        from_alex_publications = []
        for index, row in publications.iterrows():
            authors = row.get('alex_authors')

            # Skip if not a list (handles pd.NA, None, and other non-list types)
            if not isinstance(authors, list):
                continue

            # Skip empty lists
            if not authors:
                continue

            author_ids = [
                author.get('openalex_author_id') 
                for author in authors
                if author and author.get('openalex_author_id')
            ]
            from_alex_publications.extend(author_ids)

        # Find intersection: authors that appear in both name search and 
        # publication data
        common_author_ids = set(author_ids_from_search_by_name) & set(from_alex_publications)
        return list(common_author_ids)

    def find_author_id(self, embo_person_id: str) -> list[str]:
        """
        Find the author ids for the embo_person_id. This uses the overlap between
        a search by name of OpenAlex authors and the set of authors from the publications.
        """

        try:
            # Get the first row for this embo_person_id
            # (since we grouped by embo_person_id and took first)
            person_data = self.by_embo_person_id.loc[embo_person_id]

            # Extract name data with proper error handling
            last_name = person_data.get('last_name', '')
            first_name = person_data.get('first_name_plus_initials', '')

            # Handle None/NaN values
            if pd.isna(last_name) or pd.isna(first_name):
                logger.warning(
                    f"Missing name data for embo_person_id: {embo_person_id}"
                )
                return []

            # Convert to string and clean
            last_name = str(last_name).lower().strip()
            first_name = str(first_name).lower().strip()

            # Skip if names are empty after cleaning
            if not last_name:
                logger.warning(
                    f"Empty last name data for embo_person_id: {embo_person_id}"
                )
                return []

            # intersect auhtors by search and by publication
            publications = self.source_df[self.source_df['embo_person_id'] == embo_person_id]
            common_author_ids = self.author_intersection(last_name, first_name, publications)
            logger.info(f"Intersecting author_ids: {', '.join(common_author_ids)}")
            return common_author_ids

        except Exception as e:
            logger.error(f"Error finding author id for embo_person_id: {embo_person_id}: {e}")
            return None


class GapFilling:
    """
    A class to fill gaps in publication data using OpenAlex search.
    """

    def __init__(self, source_df: pd.DataFrame, cache_db_path: str = "db/gap_filling_cache.db"):
        self.source_df = source_df
        self.aggregated = None
        self.extended_df = None
        self.updated_df = None
        self.output_df = None
        self.log_df = None
        self.allowed_publication_types = ALLOWED_PUBLICATION_TYPES
        # Initialize the cache
        self.cache = RowCache(db_path=cache_db_path)
        self._log_cache_stats()
    
    def _log_cache_stats(self):
        """Log cache statistics at initialization."""
        stats = self.cache.get_cache_stats()
        logger.info(f"Cache contains {stats['total_rows']} cached rows")
        if stats['total_rows'] > 0:
            logger.info(f"First cached: {stats['first_cached']}, Last cached: {stats['last_cached']}")
    
    def add_open_alex_data_to_row(self, row) -> pd.Series:
        """
        Adds OpenAlex data to the supplied publication data. The title is used to retrieve.
        
        This method now checks the cache first before performing any searches.
        If found in cache, returns the cached result immediately.
        Otherwise, performs the search and saves the result to cache.
        
        Args:
            row: pandas.Series containing publication data with potential gaps
            
        Returns:
            pd.Series: completed publication data with filled gaps
        """
        
        # CHECK CACHE FIRST
        cached_row = self.cache.get_cached_row(row)
        if cached_row is not None:
            logger.info("Using cached result, skipping search")
            return cached_row

        # Cache miss - perform the search
        try:
            alex_publication = None
            successful_strategy = None

            alex_search = OpenAlexSearch()
            # If we have a title, try to find missing information
            title = row.get('title', '')
            title = title if pd.notna(title) or title else ''
            title = title.lower().strip(' \t\n\r.,;:!?()[]{}"\'-')

            if title:
                # SEARCH OPENALEX BY TITLE
                results = alex_search.search_by_title(title, limit=1)
                if results:
                    if results[0].type in self.allowed_publication_types:
                        alex_publication = results[0]
                        successful_strategy = 'alex_by_title'

            if not alex_publication:
                # SEARCH OPENALEX BY DOI
                doi = row.get('doi', '')
                # we test if the doi is np.na with pd.notna or if it the empty string 
                doi = doi if pd.notna(doi) and doi != '' else ''
                logger.warning(f"No OpenAlex results found for title\n'{title[:50]}'\n; trying by doi '{doi}'...'")
                if doi:
                    result = alex_search.search_by_doi(doi)
                    if result:
                        if result.type in self.allowed_publication_types:
                            alex_publication = result
                            successful_strategy = 'alex_by_doi'
                    
            if not alex_publication and title:
                # SEARCH PUBMED BY TITLE WITH GOOGLE
                logger.warning(f"No OpenAlex results found for\n'{doi}'\n trying Google on PubMed...")
                google_search = GoogleSearcher()
                pubmed_doi = google_search.google_powered_pubmed_search_by_tittle(title)
                if pubmed_doi:
                    result = alex_search.search_by_doi(pubmed_doi)
                    if result:
                        if result.type in self.allowed_publication_types:
                            alex_publication = result
                            successful_strategy = 'pubmed_pmc_with_google_by_title'

            if not alex_publication and title:
                # SEARCH WEB WITH OPENAI
                logger.warning(f"No results found by Google on Pubmed for\n'{title[:50]}'\n trying Agentic Web Search...")
                agentic_web_search = SimpleAgenticSearch()
                web_search_result = agentic_web_search.search_article_by_title(title)
                if web_search_result:
                    web_doi = web_search_result.get('doi', '')
                    if web_doi:
                        result = alex_search.search_by_doi(web_doi)
                        if result:
                            if result.type in self.allowed_publication_types:
                                alex_publication = result
                                successful_strategy = 'web_with_agent_by_title'

            if alex_publication:
                logger.info(f"Success with '{title[:50]}...'")
                best_match = alex_publication.to_dict()
                # iterate through the best_match dictionary and add the fields and values
                # rename the alex keys by prefixing them with "alex"
                for key, value in best_match.items():
                    row[f"alex_{key}"] = value
                row['successful_strategy'] = successful_strategy

            else:
                logger.warning(f"All attempts failed for '{title[:50]}...'")
                row['successful_strategy'] = 'all_searches_failed'

        except Exception as e:
            # Log the error but continue with the original data
            logger.error(f"Error searching OpenAlex for '{title[:50]}': {e}")
            # Return the original data without modifications
            row['successful_strategy'] = None

        # SAVE TO CACHE before returning
        self.cache.save_row(row)
        
        return row  # IMPORTANT: Must return the modified row

    def reconcile_row_data(self, row: pd.Series) -> pd.Series:
        """
        Reconcile the data in the row. The data obtained from the OpenAlex search is 
        compared to the data obtained after the extraction. Where necessary, the data 
        from OpenAlex is used to fill the gaps in the extracted data.
        
        Args:
            row: pandas.Series containing the row to reconcile
            
        Returns:
            pd.Series: The reconciled row
        """

        # check which doi to keep
        keep_this_doi = check_doi(row)
        if keep_this_doi:
            row['reconciled_doi'] = row[keep_this_doi]
        self.log_df.at[row.name, 'doi_status'] = keep_this_doi if keep_this_doi is not None else 'PROBLEM'

        # check which title to keep
        keep_this_title = check_title(row)
        if keep_this_title:
            row['reconciled_title'] = row[keep_this_title]
        self.log_df.at[row.name, 'title_status'] = keep_this_title if keep_this_title is not None else 'PROBLEM'

        # must return the row to be used in apply()
        return row

    def add_open_alex_data(self):
        tqdm.pandas(desc="Adding OpenAlex data", position=0, leave=True)
        df_to_process = self.aggregated if self.aggregated is not None else self.source_df
        return df_to_process.progress_apply(self.add_open_alex_data_to_row, axis=1)

    def reconcile_data(self):
        tqdm.pandas(desc="Reconciling data")
        # initialize the log dataframe
        self.log_df = pd.DataFrame(
            index=self.extended_df.index,
            columns=['doi_status', 'title_status']
        )
        updated_df = self.extended_df.copy()
        # add columns 'reconciled_doi', 'reconciled_title' to the dataframe
        updated_df['reconciled_doi'] = None
        updated_df['reconciled_title'] = None
        result = updated_df.progress_apply(self.reconcile_row_data, axis=1)
        return result

    def find_author_ids(self, updated_df: pd.DataFrame):
        tqdm.pandas(desc="Finding author ids")
        author_id_finder = AuthorIdFinder(updated_df)
        embo_person_ids = updated_df['embo_person_id'].unique()
        # we don't use apply here because we only need to find author ids once per embo_person_id
        for embo_person_id in tqdm(embo_person_ids, desc="Finding author ids"):
            author_ids = author_id_finder.find_author_id(embo_person_id)
            if author_ids:
                updated_df.loc[
                     updated_df['embo_person_id'] == embo_person_id, 
                    'member_author_ids'
                ] = ', '.join(author_ids)
            else:
                logger.warning(f"No author ids found for embo_person_id: {embo_person_id}")

    def group_data(
        self,
        df_original: pd.DataFrame,
        groupby_cols: list[str] = [],
        columns_to_drop: list[str] = []
    ) -> pd.DataFrame:
        """
        Group and aggregate a dataframe before or after gap filling:
        1. Remove unnecessary columns (publications_blob, official_keywords)
        2. Aggregate/deduplicate rows by grouping on key columns
        
        Args:
            df: The dataframe to group
            groupby_cols: List of column names to group by
            columns_to_drop: List of column names to drop
        
        Returns:
            pd.DataFrame: Grouped and aggregated dataframe ready for gap filling
        """
        df = df_original.copy()
        
        # Remove unnecessary columns if they exist
        existing_columns_to_drop = [col for col in columns_to_drop if col in df.columns]
        if existing_columns_to_drop:
            logger.info(f"Dropping columns: {', '.join(existing_columns_to_drop)}")
            df = df.drop(columns=existing_columns_to_drop)
        
        # Aggregate rows by key columns
        
        # Check which groupby columns exist in the dataframe
        existing_groupby_cols = [col for col in groupby_cols if col in df.columns]
        missing_cols = [col for col in groupby_cols if col not in df.columns]
        
        if missing_cols:
            logger.warning(f"Missing groupby columns: {', '.join(missing_cols)}")
        
        if len(existing_groupby_cols) > 0:
            logger.info(f"Aggregating rows by: {', '.join(existing_groupby_cols)}")
            # Group by the key columns and concatenate distinct values for all other columns
            df = df.groupby(existing_groupby_cols, dropna=False).agg(lambda x: '///'.join(x.dropna().astype(str).unique()))
            df = df.reset_index()
            logger.info(f"After aggregation: ({len(df_original)} -> {len(df)} rows")
        else:
            logger.warning("No groupby columns found, skipping aggregation")
        
        return df

    def fill_gaps(self):
        """
        Fill the gaps in the dataframe.
        
        Returns:
            pd.DataFrame: The dataframe with the gaps filled
        """
        # Group and aggregate: remove unnecessary columns and aggregate rows
        logger.info("Grouping source data...")
        # BRONZE
        self.aggregated = self.group_data(
            df_original=self.source_df,
            groupby_cols=['embo_person_id', 'doi', 'title', 'last_name', 'first_name_plus_initials'],
            columns_to_drop=['publications_blob', 'official_keywords']
        )
        # SILVER
        self.extended_df = self.add_open_alex_data()
        assert self.extended_df is not None, "Extended dataframe is None"
        # GOLD
        self.updated_df = self.reconcile_data()
        assert self.updated_df is not None, "Updated dataframe is None"
        self.find_author_ids(self.updated_df)
        # aggregate again to remove remaining duplicates
        logger.info("Grouping updated data...")
        # PLATINUM
        self.output_df = self.group_data(
            df_original=self.updated_df,
            groupby_cols=[
                'embo_person_id', 'reconciled_doi', 'reconciled_title',
                'last_name', 'first_name_plus_initials',
                'member_author_ids',
                'successful_strategy'
            ]
        )

    def generate_update_report(self):
        """
        Generate a nicely formated report of the updates. It deatils the number of doi changed
        the number of title changes and the number of author_id identified
        """
        if self.output_df is None:
            logger.warning("No updated dataframe available. Run fill_gaps() first.")
            return pd.DataFrame()

        doi_statuses = self.log_df['doi_status'].value_counts()
        title_statuses = self.log_df['title_status'].value_counts()
        num_original_doi_kept = doi_statuses.get('doi', 0)
        num_openalex_doi_kept = doi_statuses.get('alex_doi', 0)
        num_failed_doi_check = doi_statuses.get('PROBLEM', 0)
        num_original_title_kept = title_statuses.get('title', 0)
        num_openalex_title_kept = title_statuses.get('alex_title', 0)
        num_failed_title_check = title_statuses.get('PROBLEM', 0)
        successful_strategies = self.output_df['successful_strategy'].value_counts()
        num_rows = self.output_df.shape[0]
        num_reconciled_doi = self.output_df['reconciled_doi'].notna().sum()
        num_reconciled_title = self.output_df['reconciled_title'].notna().sum()

        num_author_id_identified = self.output_df[
            self.output_df['member_author_ids'].notna()
        ]['member_author_ids'].nunique()
        num_authors_without_author_id = self.output_df[
            self.output_df['member_author_ids'].isna()
        ]['embo_person_id'].nunique()

        num_successful_strategies = successful_strategies.sum()
        num_failed_strategies = num_rows - num_successful_strategies

        print()
        print("="*60)
        print("📋 REPORT")
        print("="*60)
        print("🔍 SEARCH STRATEGIES USED")
        print("="*60)
        print(f"Number of successful strategies: {num_successful_strategies} ({num_successful_strategies/num_rows*100:.1f}%)")
        print(f"Number of failed strategies: {num_failed_strategies} ({num_failed_strategies/num_rows*100:.1f}%)")
        print()
        print("Breakdown by strategy:")
        print("-"*60)
        for strategy, count in successful_strategies.items():
            percentage = (count/num_rows*100)
            print(f"  • {strategy:40s}: {count:4d} ({percentage:5.1f}%)")
        print()
        print("-"*60)
        print("🆔 DOI")
        print("="*60)
        print(f"Number of original DOI kept: {num_original_doi_kept}")
        print(f"Number of openalex DOI kept: {num_openalex_doi_kept}")
        print(f"❌ Number of PROBLEM DOIs: {num_failed_doi_check}")
        print()
        print(f"Number of reconciled DOIs: {num_reconciled_doi} ({num_reconciled_doi/num_rows*100:.1f}%)")
        print(f"Number of reconciled titles: {num_reconciled_title} ({num_reconciled_title/num_rows*100:.1f}%)")
        print()
        print("="*60)
        print("📖 Title")
        print("-"*60)
        print(f"Number of original title kept: {num_original_title_kept}")
        print(f"Number of openalex title kept: {num_openalex_title_kept}")
        print(f"❌ Number of PROBLEM titles: {num_failed_title_check}")
        print()
        print("="*60)
        print("🆔 Author ID")
        print("-"*60)
        print(f"Number of author_ids identified: {num_author_id_identified}")
        print(f"❌ Number of author without author_id: {num_authors_without_author_id}")
        print()
        print("="*60)
        print("List of PROBLEM DOIs")
        print("-"*60)
        self.extended_df.loc[
            self.log_df['doi_status'] == 'PROBLEM',
            ["doi", "alex_doi", "title", "alex_title"]
        ].apply(lambda x: print(f"doi: {x['doi']}\nalex_doi: {x['alex_doi']}\ntitle: {x['title']}\nalex_title: {x['alex_title']}\n\n"), axis=1)
        print("="*60)
        print("List of PROBLEM titles")
        print("-"*60)
        self.extended_df.loc[
            self.log_df['title_status'] == 'PROBLEM',
            ["title", "alex_title", "doi", "alex_doi"]
        ].apply(lambda x: print(f"title: {x['title']}\nalex_title: {x['alex_title']}\ndoi: {x['doi']}\nalex_doi: {x['alex_doi']}\n\n"), axis=1)
        print("="*60)
