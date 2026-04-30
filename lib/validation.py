import pandas as pd
import logging
from typing import Optional
import re
from rapidfuzz import fuzz, distance
from lib.config import MIN_TITLE_SIMILARITY_RATIO

logger = logging.getLogger(__name__)


def check_for_title_hallucination(merged_df: pd.DataFrame) -> tuple[int, list]:
    """
    Validate that extracted titles are actually present in the original 
    publications blob.
    
    This function checks for potential hallucination by verifying that each 
    extracted title appears in the corresponding publications_blob text.
    Text is normalized by removing punctuation, extra spaces, and tabs for 
    more accurate comparison.
    
    Args:
        merged_df: DataFrame containing merged publication data with 'title' and 
                   'publications_blob' columns
    
    Returns:
        tuple: (count of hallucinated titles, list of details for each 
                hallucinated title)
    """
    def _clean_text_for_comparison(text: str) -> str:
        """
        Clean text for comparison by keeping only alphanumeric characters.
        
        Strategy:
        1. Convert to lowercase
        2. Keep only alphanumeric characters (a-z, 0-9)
        3. Remove everything else (punctuation, spaces, special characters)
        
        This radical approach handles all possible variations:
        - "BUB recruitment" → "bubrecruitment"
        - "BUBrecruitment" → "bubrecruitment"
        - "IL-2" / "IL—2" / "IL 2" → "il2"
        - "Smith & Jones" / "Smith and Jones" → different, but punctuation/spacing
          variations of the same text will match
        
        Args:
            text: Text to clean
            
        Returns:
            Cleaned text string containing only lowercase alphanumeric characters
        """
        text = text.lower()
        # Keep only alphanumeric characters (removes all punctuation, spaces, etc.)
        text = re.sub(r'[^a-z0-9]', '', text)
        return text
    
    titles_not_in_publications_blob = 0
    titles_not_found_list = []
    
    for _, row in merged_df.iterrows():
        if (pd.notna(row['title']) and row['title'] != '' and 
            pd.notna(row['publications_blob']) and 
            row['publications_blob'] != ''):
            title_clean = _clean_text_for_comparison(row['title'])
            blob_clean = _clean_text_for_comparison(row['publications_blob'])

            # First check for exact substring match
            if title_clean in blob_clean:
                continue
            
            # If not found exactly, check for match with edit distance ≤ 1
            # This tolerates a single typo (insertion, deletion, or substitution)
            found_with_typo = False
            title_len = len(title_clean)
            
            # Check all substrings of blob_clean with length within ±1 of title length
            for length in [title_len - 1, title_len, title_len + 1]:
                if length < 1:
                    continue
                for i in range(len(blob_clean) - length + 1):
                    substring = blob_clean[i:i + length]
                    # Use Levenshtein distance - allow 1 difference
                    if distance.Levenshtein.distance(title_clean, substring) <= 1:
                        found_with_typo = True
                        break
                if found_with_typo:
                    break
            
            if not found_with_typo:
                titles_not_in_publications_blob += 1
                titles_not_found_list.append({
                    'original_row_id': row['original_row_id'],
                    'embo_person_id': row['embo_person_id'],
                    'last_name': row['last_name'],
                    'first_name_plus_initials': row['first_name_plus_initials'],
                    'title': row['title'],
                    'doi': row.get('doi', '')   
                })
    
    return titles_not_in_publications_blob, titles_not_found_list

 
def check_for_preprint_doi(row: pd.Series) -> Optional[str]:
    """
    Check if the doi is a preprint doi.
    """
    doi = row.get('doi', '')
    doi = doi if pd.notna(doi) else ''
    alex_doi = row.get('alex_doi', '')
    alex_doi = alex_doi if pd.notna(alex_doi) else ''
    bioarxiv_prefix = '10.1101/'
    if (
        bioarxiv_prefix in doi and # doi is a preprint
        bioarxiv_prefix not in alex_doi and # alex_doi is not a preprint
        alex_doi and # alex_doi is not empty
        check_title(row) is not None
    ):
        return 'alex_doi'  # return the not preprint doi
    if (
        bioarxiv_prefix in alex_doi and 
        bioarxiv_prefix not in doi and 
        doi and
        check_title(row) is not None
    ):
        return 'doi'
    return None


def check_for_prelights_doi(row: pd.Series) -> Optional[str]:
    """
    Check if the doi is a preprint doi.
    """
    doi = row.get('doi', '')
    doi = doi if pd.notna(doi) else ''
    alex_doi = row.get('alex_doi', '')
    alex_doi = alex_doi if pd.notna(alex_doi) else ''
    prelights_doi = r'10\.1242/prelights'
    prelights_regex = re.compile(prelights_doi)
    if (
        prelights_regex.search(doi) and
        not prelights_regex.search(alex_doi)
        and alex_doi
        and check_title(row) is not None
    ):
        return 'alex_doi'
    if (
        prelights_regex.search(alex_doi) and
        not prelights_regex.search(doi)
        and doi
        and check_title(row) is not None
    ):
        return 'doi'
    return None


def check_for_faculty_opinions_doi(row: pd.Series) -> Optional[str]:
    """
    Check if the doi is a faculty opinions doi.
    """
    doi = row.get('doi', '')
    doi = doi if pd.notna(doi) else ''
    alex_doi = row.get('alex_doi', '')
    alex_doi = alex_doi if pd.notna(alex_doi) else ''
    faculty_opinions_doi = r'10\.3410/f\.\d+\.\d+'
    faculty_opinions_regex = re.compile(faculty_opinions_doi)
    if (
        faculty_opinions_regex.search(doi) and
        not faculty_opinions_regex.search(alex_doi)
        and alex_doi
        and check_title(row) is not None
    ):
        return 'alex_doi'
    if (
        faculty_opinions_regex.search(alex_doi) and
        not faculty_opinions_regex.search(doi)
        and doi
        and check_title(row) is not None
    ):
        return 'doi'
    return None


def check_doi_for_typos(row: pd.Series) -> Optional[str]:
    """
    Check if 'doi' contains common typos (missing dots or extra spaces) 
    compared to 'alex_doi'.
    
    This function detects cases where the human-provided DOI has:
    - Missing dot(s) (e.g., "101101" instead of "10.1101")
    - Extra space(s) (e.g., "10.11 01" instead of "10.1101")
    
    If such typos are detected and correcting them would match alex_doi,
    the function recommends using alex_doi instead.
    
    Args:
        row: Series containing 'doi' and 'alex_doi' fields
        
    Returns:
        str: 'alex_doi' if doi has typos that match alex_doi when corrected,
             None otherwise
    """
    doi = row.get('doi', '')
    doi = doi if pd.notna(doi) else ''
    alex_doi = row.get('alex_doi', '')
    alex_doi = alex_doi if pd.notna(alex_doi) else ''
    
    # Need both DOIs to compare
    if not doi or not alex_doi:
        return None
    
    # Normalize: lowercase and strip
    doi_clean = doi.lower().strip()
    
    # Remove the https://doi.org/ prefix from alex_doi for comparison
    alex_doi_core = alex_doi.lower().strip().replace('https://doi.org/', '').replace('http://doi.org/', '')
    
    # Check 1: Does doi have extra spaces that, when removed, match alex_doi?
    doi_no_spaces = doi_clean.replace(' ', '')
    if doi_no_spaces == alex_doi_core and doi_clean != doi_no_spaces:
        logger.warning(
            f"DOI has extra space(s): '{doi_clean}' -> '{doi_no_spaces}' matches alex_doi"
        )
        return 'alex_doi'
    
    # Check 2: Is doi missing dot(s)?
    # Remove all dots from both and compare - if they match but originals don't,
    # then there's a dot placement issue (could be anywhere in the DOI)
    doi_no_dots = doi_no_spaces.replace('.', '')
    alex_doi_no_dots = alex_doi_core.replace('.', '')
    
    if doi_no_dots == alex_doi_no_dots and doi_no_spaces != alex_doi_core:
        logger.warning(
            f"DOI has dot placement issue: '{doi_clean}' differs from alex_doi in dot placement"
        )
        return 'alex_doi'
    
    return None


def check_doi(data: pd.Series) -> str:
    """
    Check if 'doi' and alex_doi are the same.  When possible, the OpenAlex DOI is returned.
    
    Args:
        data: Dictionary containing 'doi' and 'alex_doi' fields
        
    Returns:
        str: 'doi' if they match or if opean alex is empty |
             'alex_doi' if original is empty but alex has one |
              None if there's a mismatch
    """
    # check if 'doi' and alex_doi are the same
    # OpenAlex doi has the https://doi.org/ prefix, the extracted data usually does not
    # transform nan into empty string
    original_doi = data['doi'] if pd.notna(data['doi']) else ''
    alex_doi = data['alex_doi'] if pd.notna(data['alex_doi']) else ''
    
    original_doi = original_doi.lower().strip()
    alex_doi = alex_doi.lower().strip()
    
    # the doi are the same, we return the nice openalex doi
    if original_doi and alex_doi and original_doi in alex_doi:
        return 'alex_doi'
     
    # Check for typos in doi (missing dots or extra spaces)
    if original_doi and alex_doi:
        typo_check = check_doi_for_typos(data)
        if typo_check:
            return typo_check
     
    # the dois are not empty but are not the same, maybe one is a preprint, we return the other one
    if original_doi and alex_doi:
        not_the_preprint_doi = check_for_preprint_doi(data)
        if not_the_preprint_doi:
            return not_the_preprint_doi

    if not original_doi and alex_doi:
        return 'alex_doi'

    if original_doi and not alex_doi:
        logger.warning(f"doi from extracted data but not from openalex: {original_doi}")
        return 'doi'
    else:
        logger.warning(f"DOIs missing or mismatching:\n\tdoi:\t{original_doi}\n\talex_doi:\t{alex_doi}")
        return None


def check_title(data: pd.Series) -> Optional[str]:
    """
    Reconcile titles using fuzzy matching with rapidfuzz.
    
    Args:
        data: Dictionary containing 'title' and 'alex_title' fields
        
    Returns:
        str: 'title' or 'alex_title' depending on which to keep, None if mismatch
    """
    title = data['title'] if pd.notna(data['title']) else ''
    alex_title = data['alex_title'] if pd.notna(data['alex_title']) else ''

    # if any of the title is missing, they cannot be considered the same
    if not title or not alex_title:
        logger.warning(f"Title missing: {title} or {alex_title}")
        return None
    
    stripping_characters = ' \t\n\r.,;:!?()[]{}"\'-'
    title = title.lower().strip(stripping_characters)
    alex_title = alex_title.lower().strip(stripping_characters)
    
    # Exact match (case-insensitive)
    if title == alex_title:
        return 'alex_title'
        
    # Substring matches
    if alex_title in title:
        logger.warning(
            f"Alex title subset of original: {alex_title} in {title}"
        )
        return 'alex_title'
    
    if title in alex_title:
        logger.warning(
            f"Original title subset of Alex: {title} in {alex_title}"
        )
        return 'alex_title'
        
    if title and not alex_title:
        logger.warning(f"Title from extracted data but not from openalex: {title}")
        return 'title'
    
    if not title and alex_title:
        logger.warning(f"Title from openalex but not from extracted data: {alex_title}")
        return 'alex_title'

    # Fuzzy matching using rapidfuzz
    similarity_ratio = fuzz.ratio(title, alex_title)
    if similarity_ratio > MIN_TITLE_SIMILARITY_RATIO:
        logger.warning(
            f"Title partial similarity still acceptable: {similarity_ratio:.1f}%"
        )
        return 'alex_title'
    else:
        logger.warning(
            f"Title mismatch:\n\textracted:\t{title}\n\tOpenAlex:\t{alex_title} "
            f"\n\tsimilarity: {similarity_ratio:.1f}%"
        )
        return None
    