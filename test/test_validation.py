import pandas as pd
from unittest.mock import patch

from lib.validation import (
    check_for_title_hallucination,
    check_doi,
    check_doi_for_typos,
    check_title,
    check_for_preprint_doi,
    check_for_prelights_doi,
    check_for_faculty_opinions_doi
)


class TestCheckForTitleHallucination:
    """Test cases for the check_for_title_hallucination function."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Sample data with titles that should be found in publications_blob
        self.valid_data = pd.DataFrame({
            'original_row_id': [1, 2, 3],
            'embo_person_id': ['A001', 'A002', 'A003'],
            'last_name': ['Smith', 'Johnson', 'Williams'],
            'first_name_plus_initials': ['J.', 'M.', 'R.'],
            'title': [
                'The Role of AI in Science',
                'Machine Learning Applications',
                'Data Science Fundamentals'
            ],
            'publications_blob': [
                'The Role of AI in Science. This paper discusses...',
                'Machine Learning Applications in various fields...',
                'Data Science Fundamentals and their importance...'
            ],
            'doi': ['10.1234/abc', '10.5678/def', '10.9012/ghi']
        })
        
        # Sample data with hallucinated titles
        self.hallucinated_data = pd.DataFrame({
            'original_row_id': [1, 2, 3],
            'embo_person_id': ['A001', 'A002', 'A003'],
            'last_name': ['Smith', 'Johnson', 'Williams'],
            'first_name_plus_initials': ['J.', 'M.', 'R.'],
            'title': [
                'The Role of AI in Science',
                'Machine Learning Applications',
                'Completely Different Title'
            ],
            'publications_blob': [
                'The Role of AI in Science. This paper discusses...',
                'Machine Learning Applications in various fields...',
                'Data Science Fundamentals and their importance...'
            ],
            'doi': ['10.1234/abc', '10.5678/def', '10.9012/ghi']
        })
        
        # Sample data with edge cases (punctuation, whitespace)
        self.edge_case_data = pd.DataFrame({
            'original_row_id': [1, 2, 3],
            'embo_person_id': ['A001', 'A002', 'A003'],
            'last_name': ['Smith', 'Johnson', 'Williams'],
            'first_name_plus_initials': ['J.', 'M.', 'R.'],
            'title': [
                'The Role of AI in Science.',
                '  Machine Learning Applications  ',
                'Data Science Fundamentals!'
            ],
            'publications_blob': [
                'The Role of AI in Science. This paper discusses...',
                'Machine Learning Applications in various fields...',
                'Data Science Fundamentals and their importance...'
            ],
            'doi': ['10.1234/abc', '10.5678/def', '10.9012/ghi']
        })
        
        # Sample data with empty/missing values
        self.empty_data = pd.DataFrame({
            'original_row_id': [1, 2, 3, 4],
            'embo_person_id': ['A001', 'A002', 'A003', 'A004'],
            'last_name': ['Smith', 'Johnson', 'Williams', 'Brown'],
            'first_name_plus_initials': ['J.', 'M.', 'R.', 'K.'],
            'title': [
                'The Role of AI in Science',
                '',  # Empty title
                None,  # None title
                'Valid Title'
            ],
            'publications_blob': [
                'The Role of AI in Science. This paper discusses...',
                'Some publications here...',
                'More publications...',
                'Valid Title is mentioned here...'
            ],
            'doi': ['10.1234/abc', '10.5678/def', '10.9012/ghi', '10.3456/jkl']
        })
    
    def test_check_for_title_hallucination_all_valid(self):
        """Test when all titles are found in publications_blob."""
        count, details = check_for_title_hallucination(self.valid_data)
        
        assert count == 0
        assert len(details) == 0
    
    def test_check_for_title_hallucination_with_hallucinations(self):
        """Test when some titles are not found in publications_blob."""
        count, details = check_for_title_hallucination(self.hallucinated_data)
        
        assert count == 1
        assert len(details) == 1
        assert details[0]['title'] == 'Completely Different Title'
        assert details[0]['embo_person_id'] == 'A003'
        assert details[0]['last_name'] == 'Williams'
    
    def test_check_for_title_hallucination_edge_cases(self):
        """Test with punctuation and whitespace variations."""
        count, details = check_for_title_hallucination(self.edge_case_data)
        
        # All should be valid after cleaning
        assert count == 0
        assert len(details) == 0
    
    def test_check_for_title_hallucination_empty_values(self):
        """Test with empty and None values."""
        count, details = check_for_title_hallucination(self.empty_data)
        
        # Should only process rows with valid titles and publications_blob
        assert count == 0
        assert len(details) == 0
    
    def test_check_for_title_hallucination_empty_dataframe(self):
        """Test with empty DataFrame."""
        empty_df = pd.DataFrame()
        count, details = check_for_title_hallucination(empty_df)
        
        assert count == 0
        assert len(details) == 0
    
    def test_check_for_title_hallucination_whitespace_handling(self):
        """Test that whitespace variations (double spaces, tabs, etc.) are properly handled."""
        # Test data with various whitespace issues in publications_blob
        whitespace_data = pd.DataFrame({
            'original_row_id': [1, 2, 3, 4, 5],
            'embo_person_id': ['A001', 'A002', 'A003', 'A004', 'A005'],
            'last_name': ['Smith', 'Johnson', 'Williams', 'Brown', 'Davis'],
            'first_name_plus_initials': ['J.', 'M.', 'R.', 'K.', 'L.'],
            'title': [
                'The Role of AI in Science',
                'Machine Learning Applications',
                'Data Science Fundamentals',
                'Neural Network Analysis',
                'Quantum Computing Research'
            ],
            'publications_blob': [
                'The Role of AI in Science. This paper discusses...',  # Normal case
                ('Machine  Learning  Applications  in  various  fields...'),  # Double spaces
                'Data\tScience\tFundamentals\tand\ttheir\timportance...',  # Tabs
                'Neural\nNetwork\nAnalysis\nand\nits\napplications...',  # Newlines
                'Quantum   Computing   Research   with   multiple   spaces...'  # Triple spaces
            ],
            'doi': ['10.1234/abc', '10.5678/def', '10.9012/ghi',
                    '10.3456/jkl', '10.7890/mno']
        })
        
        count, details = check_for_title_hallucination(whitespace_data)
        
        # All titles should be found after whitespace normalization
        assert count == 0
        assert len(details) == 0
    
    def test_check_for_title_hallucination_mixed_whitespace(self):
        """Test with mixed whitespace characters and edge cases."""
        mixed_whitespace_data = pd.DataFrame({
            'original_row_id': [1, 2, 3],
            'embo_person_id': ['A001', 'A002', 'A003'],
            'last_name': ['Smith', 'Johnson', 'Williams'],
            'first_name_plus_initials': ['J.', 'M.', 'R.'],
            'title': [
                'The Role of AI in Science',
                'Machine Learning Applications',
                'Data Science Fundamentals'
            ],
            'publications_blob': [
                'The Role of AI in Science. This paper discusses...',  # Normal
                'Machine\t Learning \tApplications\t in\t various\t fields...',  # Mixed tabs and spaces
                'Data\n Science\n Fundamentals\n and\n their\n importance...'  # Mixed newlines and spaces
            ],
            'doi': ['10.1234/abc', '10.5678/def', '10.9012/ghi']
        })
        
        count, details = check_for_title_hallucination(mixed_whitespace_data)
        
        # All titles should be found after whitespace normalization
        assert count == 0
        assert len(details) == 0
    
    def test_check_for_title_hallucination_whitespace_in_title(self):
        """Test when the title itself has whitespace issues."""
        title_whitespace_data = pd.DataFrame({
            'original_row_id': [1, 2, 3],
            'embo_person_id': ['A001', 'A002', 'A003'],
            'last_name': ['Smith', 'Johnson', 'Williams'],
            'first_name_plus_initials': ['J.', 'M.', 'R.'],
            'title': [
                'The  Role  of  AI  in  Science',  # Double spaces in title
                'Machine\tLearning\tApplications',  # Tabs in title
                'Data\nScience\nFundamentals'  # Newlines in title
            ],
            'publications_blob': [
                'The Role of AI in Science. This paper discusses...',
                'Machine Learning Applications in various fields...',
                'Data Science Fundamentals and their importance...'
            ],
            'doi': ['10.1234/abc', '10.5678/def', '10.9012/ghi']
        })
        
        count, details = check_for_title_hallucination(title_whitespace_data)
        
        # All titles should be found after whitespace normalization
        assert count == 0
        assert len(details) == 0
    
    def test_check_for_title_hallucination_real_world_case(self):
        """Test with real-world publication data from EMBO profile."""
        publications_blob = """
1. T. Givony, D. Leshkowitz, D. Del Castillo, S. Nevo, N. Kadouri, B. Dassa, Y. Gruper, R. Khalaila, O. Ben-Nun, T. Gome, J. Dobeš, S. Ben-Dor, M. Kedmi, H. Keren-Shaul, R. Heffner-Krausz, Z. Porat, O. Golani, Y. Addadi, O. Brenner, D. D. Lo, Y. Goldfarb & J. ABRAMSON, Thymic mimetic cells function beyond self-tolerance. Nature 2023, https://doi.org/10.1038/s41586-023-06512-8

2. Y. Gruper, A.S.B. Wolff, L. Glanz, F. Spoutil, J. Dobeš, et al and J. ABRAMSON, APS-1 and celiac patients reveal autoimmune amelogenesis imperfecta, "Nature 2023 (in press)"

3. Dobeš, J., Ben-Nun O, Binyamin, A., Oftedal, B.E., Goldfarb, Y., Kadouri, N., Gropper, Y., Givony, T., Filipp, D., Husebye, E.S. & J. ABRAMSON. Extrathymic expression of AIRE essential for induction of Candida-specific Th17 response. Nature Immunology 2022, 23, 1098–1108; DOI: 10.1038/s41590-022-01247-6

4. C Bornstein, S Nevo , A Giladi, V Kadouri, M Pouzolles, F Gerbe, E David, A Machado, A Chuprin, B Tóth, O Goldberg, S Itzkovitz, N Taylor, P Jay, VS Zimmermann, J. ABRAMSON *, I Amit*: Single-cell mapping of the thymic stroma identifies IL-25-producing tuft epithelial cells; Nature 2018, 559(7715):622-626 DOI: 10.1038/s41586-018-0346-1

5. Y. Herzig, S. Nevo, C. Bornstein, MR. Brezis, S. Ben-Hur, A. Shkedy, M. Eisenberg, B. Levi, M. Delacher, Y. Goldfarb, E. David L. Weinberger, S Viukov, S. Ben-Dor, M. Giraud, J. Hanna, A. Breiling, F Lyko, I Amit, M. Feuerer & J. ABRAMSON: Transcriptional programs controlling the expression of the Autoimmune regulator gene. Nature Immunology, 2017, 18(2), 161-172; DOI: 10.1038/ni.3638

6. A. Chuprin, A. Avin, Y. Goldfarb, Y. Herzig, B. Levi, A. Jacob, A. Sela, S. Katz, M. Grossman, C. Guyon, M. Rathaus, HY. Cohen, I. Sagi, M. Giraud, MW. McBurney, ES. Husebye & J. ABRAMSON: The deacetylase Sirt1 is an essential regulator of Aire- mediated induction of central immunological tolerance. Nature Immunology, 2015, 16(7):737-45;
"""
        
        real_world_data = pd.DataFrame({
            'original_row_id': [1],
            'embo_person_id': ['ABRAMSON001'],
            'last_name': ['Abramson'],
            'first_name_plus_initials': ['J.'],
            'title': ['APS-1 and celiac patients reveal autoimmune amelogenesis imperfecta'],
            'publications_blob': [publications_blob],
            'doi': ['']
        })
        
        count, details = check_for_title_hallucination(real_world_data)
        
        # The title should be found in publication #2 of the blob
        assert count == 0
        assert len(details) == 0
    
    def test_check_for_title_hallucination_real_world_hallucinated(self):
        """Test with real-world publication data where title is hallucinated."""
        publications_blob = """
1. T. Givony, D. Leshkowitz, D. Del Castillo, S. Nevo, N. Kadouri, B. Dassa, Y. Gruper, R. Khalaila, O. Ben-Nun, T. Gome, J. Dobeš, S. Ben-Dor, M. Kedmi, H. Keren-Shaul, R. Heffner-Krausz, Z. Porat, O. Golani, Y. Addadi, O. Brenner, D. D. Lo, Y. Goldfarb & J. ABRAMSON, Thymic mimetic cells function beyond self-tolerance. Nature 2023, https://doi.org/10.1038/s41586-023-06512-8

2. Y. Gruper, A.S.B. Wolff, L. Glanz, F. Spoutil, J. Dobeš, et al and J. ABRAMSON, APS-1 and celiac patients reveal autoimmune amelogenesis imperfecta, "Nature 2023 (in press)"

3. Dobeš, J., Ben-Nun O, Binyamin, A., Oftedal, B.E., Goldfarb, Y., Kadouri, N., Gropper, Y., Givony, T., Filipp, D., Husebye, E.S. & J. ABRAMSON. Extrathymic expression of AIRE essential for induction of Candida-specific Th17 response. Nature Immunology 2022, 23, 1098–1108; DOI: 10.1038/s41590-022-01247-6
"""
        
        # Title that is NOT in the publications blob - a hallucination
        hallucinated_data = pd.DataFrame({
            'original_row_id': [1],
            'embo_person_id': ['ABRAMSON001'],
            'last_name': ['Abramson'],
            'first_name_plus_initials': ['J.'],
            'title': ['Novel mechanisms of thymic selection in autoimmune disorders'],
            'publications_blob': [publications_blob],
            'doi': ['10.1234/fake']
        })
        
        count, details = check_for_title_hallucination(hallucinated_data)
        
        # The title should NOT be found in the blob
        assert count == 1
        assert len(details) == 1
        assert details[0]['title'] == 'Novel mechanisms of thymic selection in autoimmune disorders'
        assert details[0]['embo_person_id'] == 'ABRAMSON001'
        assert details[0]['last_name'] == 'Abramson'
        assert details[0]['doi'] == '10.1234/fake'
    
    def test_check_for_title_hallucination_hyphen_variations(self):
        """Test with real-world case where hyphens and spaces vary in title vs blob."""
        publications_blob = """Pascual G, Avgustinova A, Mejetta S, Martin M, Castellanos A, Otto-Attolini C, Berenguer A, Prats N, Toll A, Hueto JA, Bescos C, Di Croce L, and BENITAH SA. Targeting metastasis-initiating cells through the fatty acid receptor CD36. Nature (2016) (in press).

Rinaldi L, Datta D, Serrat J, Morey L, Solanas G, Avgustinova A, Blanco E, Pons JI, Matallanas D, Von Kriegsheim A, Di Croce L, and BENITAH SA. Dnmt3a and Dnmt3b Associate with Enhancers to Regulate Human Epidermal Stem Cell Homeostasis. Cell Stem Cell 19(4):491-501 (2016).

Janich P, Toufighi K, Solanas G, Luis NM, Minkwitz S, Serrano L, Lehner B, and BENITAH SA. Human epidermal stem cell function is regulated by circadian oscillations. Cell Stem Cell 13(6):745-53 (2013).

Janich P, Pascual G, Merlos-Suárez A, Batlle E, Ripperger J, Albrecht U, Cheng HY, Obrietan K, Di Croce L, and BENITAH SA. The circadian molecular clock creates epidermal stem cell heterogeneity. Nature 480(7376):209-14 (2011).

Luis NM, Morey L, Mejetta S, Pascual G, Janich P, Kuebler B, Cozutto L, Roma G, Nascimento E, Frye M, Di Croce L, and BENITAH SA. Regulation of human epidermal stem cell proliferation and senescence requires polycomb- dependent and -independent functions of Cbx4. Cell Stem Cell 9(3):233-46 (2011).

Uribesalgo I, Buschbeck M, Gutiérrez A, Teichmann S, Demajo S, Kuebler B, Nomdedéu JF, Martín-Caballero J, Roma G, BENITAH SA *, and Di Croce L*. E-box-independent regulation of transcription and differentiation by MYC. Nat Cell Biol 13(12):1443-9 (2011) (*co-corresponding authors).

"""
        
        # Title has "polycomb-dependent and -independent" while blob has "polycomb- dependent and -independent"
        # (note the space after the first hyphen in the blob)
        real_world_data = pd.DataFrame({
            'original_row_id': [1],
            'embo_person_id': ['BENITAH001'],
            'last_name': ['Benitah'],
            'first_name_plus_initials': ['S.A.'],
            'title': ['Regulation of human epidermal stem cell proliferation and senescence requires polycomb-dependent and -independent functions of Cbx4'],
            'publications_blob': [publications_blob],
            'doi': ['']
        })
        
        count, details = check_for_title_hallucination(real_world_data)
        
        # The title should be found despite hyphen/space variations
        assert count == 0
        assert len(details) == 0
    
    def test_check_for_title_hallucination_ampersand_and_at_sign(self):
        """Test that ampersands (&) and at-signs (@) are properly removed."""
        # Test with & and @ characters - they should be removed from both title and blob
        data_with_special_chars = pd.DataFrame({
            'original_row_id': [1, 2, 3],
            'embo_person_id': ['TEST001', 'TEST002', 'TEST003'],
            'last_name': ['Test', 'Test', 'Test'],
            'first_name_plus_initials': ['T.', 'T.', 'T.'],
            'title': [
                'Smith & Jones genetic study',
                'Analysis @ cellular level in cells',
                'Research on ABC & DEF genes'
            ],
            'publications_blob': [
                # Same text but with & in the blob too
                'Smith & Jones genetic study and their findings...',
                # Same text but with @ in the blob too  
                'Analysis @ cellular level in cells across organisms...',
                # Same spacing around & (both have spaces)
                'Research on ABC & DEF genes in populations...'
            ],
            'doi': ['', '', '']
        })
        
        count, details = check_for_title_hallucination(data_with_special_chars)
        
        # All titles should be found (& and @ removed from both title and blob)
        assert count == 0
        assert len(details) == 0
    
    def test_check_for_title_hallucination_various_dash_types(self):
        """Test that different types of dashes are properly handled."""
        # Test with hyphen, em-dash, en-dash, and minus sign
        data_with_dashes = pd.DataFrame({
            'original_row_id': [1, 2, 3, 4],
            'embo_person_id': ['TEST001', 'TEST002', 'TEST003', 'TEST004'],
            'last_name': ['Test', 'Test', 'Test', 'Test'],
            'first_name_plus_initials': ['T.', 'T.', 'T.', 'T.'],
            'title': [
                'IL-2 receptor mediated signaling',  # Regular hyphen
                'IL—2 receptor mediated signaling',  # Em-dash
                'IL–2 receptor mediated signaling',  # En-dash
                'IL−2 receptor mediated signaling'   # Minus sign
            ],
            'publications_blob': [
                # All use different dash types but should match
                'IL-2 receptor mediated signaling in T cells...',
                'IL-2 receptor mediated signaling in T cells...',
                'IL-2 receptor mediated signaling in T cells...',
                'IL-2 receptor mediated signaling in T cells...'
            ],
            'doi': ['', '', '', '']
        })
        
        count, details = check_for_title_hallucination(data_with_dashes)
        
        # All titles should be found (alphanumeric only: all become "il2receptor...")
        assert count == 0
        assert len(details) == 0
    
    def test_check_for_title_hallucination_spacing_variations(self):
        """Test real-world case where spacing differs between title and blob."""
        publications_blob = """
Hiruma, Y, Sacristan C, Pachis ST, Adamopoulos A, Kuijt T, Ubbink M, Von Castelmur E, Perrakis A, KOPS GJPL. Competition between MPS1 and microtubules at kinetochores regulates spindle checkpoint signaling. Science 348 (2015), 1264-67.

Vleugel M, Omerzu M, Groenewold V, Hadders MA, Lens SM, KOPS GJPL. Sequential multisite phospho-regulation of KNL1-BUB3 interfaces at mitotic kinetochores. Mol Cell 57 (2015), 824-35.

Nijenhuis W, Vallardi G, Teixeira A, KOPS GJPL*, Saurin AT*. Negative feedback at kinetochores underlies a responsive spindle checkpoint signal. Nat Cell Biol 16 (2014), 1257-64. *equal contribution and correspondence.

Vleugel M, Tromer E, Omerzu M, Groenewold V, Nijenhuis W, Snel B, KOPS GJPL. Arrayed BUBrecruitment modules in the kinetochore scaffold KNL1 promote accurate chromosome segregation. J Cell Biol 203 (2013), 943-55.

Suijkerbuijk SJE, Vleugel M, Teixeira A, KOPS GJPL. Integration of kinase and phosphatase activities by BUBR1 ensures formation of stable kinetochore-microtubule attachments. Dev Cell 23 (2012), 745-755.

Vleugel M, Hoogendoorn E, Snel B, KOPS GJPL. Evolution and function of the mitotic checkpoint. Dev Cell 23 (2012), 239-50.

"""
        # Title has "BUB recruitment" (with space) but blob has "BUBrecruitment" (no space)
        # With alphanumeric-only cleaning, both become "arrayedbubrecruitmentmodules..."
        real_world_data = pd.DataFrame({
            'original_row_id': [1],
            'embo_person_id': ['KOPS001'],
            'last_name': ['Kops'],
            'first_name_plus_initials': ['G.J.P.L.'],
            'title': ['Arrayed BUB recruitment modules in the kinetochore scaffold KNL1 promote accurate chromosome segregation'],
            'publications_blob': [publications_blob],
            'doi': ['']
        })
        
        count, details = check_for_title_hallucination(real_world_data)
        
        # Title should be found despite "BUB recruitment" vs "BUBrecruitment"
        assert count == 0
        assert len(details) == 0
    
    def test_check_for_title_hallucination_single_typo_tolerance(self):
        """Test that a single typo is tolerated (edit distance ≤ 1)."""
        # Test various single-character typos
        data_with_typos = pd.DataFrame({
            'original_row_id': [1, 2, 3, 4],
            'embo_person_id': ['TEST001', 'TEST002', 'TEST003', 'TEST004'],
            'last_name': ['Test', 'Test', 'Test', 'Test'],
            'first_name_plus_initials': ['T.', 'T.', 'T.', 'T.'],
            'title': [
                'Regulation of cell proliferation',  # Correct
                'Regulatian of cell proliferation',  # One substitution: o→a
                'Regulaton of cell proliferation',   # One deletion: i missing
                'Regulattion of cell proliferation'  # One insertion: extra t
            ],
            'publications_blob': [
                'Regulation of cell proliferation in tissues...',
                'Regulation of cell proliferation in tissues...',
                'Regulation of cell proliferation in tissues...',
                'Regulation of cell proliferation in tissues...'
            ],
            'doi': ['', '', '', '']
        })
        
        count, details = check_for_title_hallucination(data_with_typos)
        
        # All should be found - exact match or within edit distance of 1
        assert count == 0
        assert len(details) == 0
    
    def test_check_for_title_hallucination_two_typos_rejected(self):
        """Test that two typos are NOT tolerated (edit distance > 1)."""
        # Test with two character differences - should be flagged as hallucination
        data_with_two_typos = pd.DataFrame({
            'original_row_id': [1],
            'embo_person_id': ['TEST001'],
            'last_name': ['Test'],
            'first_name_plus_initials': ['T.'],
            'title': ['Regulatian of cel proliferation'],  # Two typos: o→a and l→ll
            'publications_blob': ['Regulation of cell proliferation in tissues...'],
            'doi': ['']
        })
        
        count, details = check_for_title_hallucination(data_with_two_typos)
        
        # Should be flagged as hallucination (2 typos exceeds tolerance)
        assert count == 1
        assert len(details) == 1
        assert details[0]['title'] == 'Regulatian of cel proliferation'


class TestCheckDoi:
    """Test cases for the check_doi function."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.matching_data = {
            'doi': '10.1234/abc',
            'alex_doi': '10.1234/abc'
        }
        
        self.original_empty_data = {
            'doi': None,
            'alex_doi': '10.1234/abc'
        }
        
        self.alex_empty_data = {
            'doi': '10.1234/abc',
            'alex_doi': None
        }
        
        self.original_has_doi_alex_empty_data = {
            'doi': '10.1234/abc',
            'alex_doi': None
        }
        
        self.both_empty_data = {
            'doi': None,
            'alex_doi': None
        }
        
        self.mismatch_data = {
            'doi': '10.1234/abc',
            'alex_doi': '10.5678/def'
        }
    
    def test_check_doi_matching(self):
        """Test when DOIs match."""
        result = check_doi(self.matching_data)
        # When DOIs match, check_doi returns 'alex_doi' (preferred format)
        assert result == 'alex_doi'
    
    def test_check_doi_original_empty(self):
        """Test when original DOI is empty but alex has one."""
        result = check_doi(self.original_empty_data)
        assert result == 'alex_doi'
    
    def test_check_doi_alex_empty(self):
        """Test when alex DOI is empty but original has one."""
        with patch('lib.validation.logger') as mock_logger:
            result = check_doi(self.alex_empty_data)
            # Should return 'doi' when original has one but alex doesn't
            assert result == 'doi'
            mock_logger.warning.assert_called_once()
    
    def test_check_doi_both_empty(self):
        """Test when both DOIs are empty."""
        result = check_doi(self.both_empty_data)
        # When both are None, they don't match the first condition 
        # (data['doi'] is falsy) so it falls through to the else clause
        assert result is None
    
    def test_check_doi_mismatch(self):
        """Test when DOIs don't match."""
        with patch('lib.validation.logger') as mock_logger:
            result = check_doi(self.mismatch_data)
            assert result is None
            mock_logger.warning.assert_called_once()
    
    def test_check_doi_with_https_prefix(self):
        """Test when alex_doi has https://doi.org/ prefix and matches."""
        row = pd.Series({
            'doi': '10.1234/abc',
            'alex_doi': 'https://doi.org/10.1234/abc'
        })
        result = check_doi(row)
        assert result == 'alex_doi'
    
    def test_check_doi_with_http_prefix(self):
        """Test when alex_doi has http://doi.org/ prefix and matches."""
        row = pd.Series({
            'doi': '10.1234/abc',
            'alex_doi': 'http://doi.org/10.1234/abc'
        })
        result = check_doi(row)
        assert result == 'alex_doi'
    
    def test_check_doi_integration_with_typos_extra_space(self):
        """Integration test: check_doi should detect and fix extra spaces."""
        row = pd.Series({
            'doi': '10.11 01/2024.123',
            'alex_doi': 'https://doi.org/10.1101/2024.123'
        })
        with patch('lib.validation.logger') as mock_logger:
            result = check_doi(row)
            assert result == 'alex_doi'
            mock_logger.warning.assert_called()
    
    def test_check_doi_integration_with_typos_missing_dot(self):
        """Integration test: check_doi should detect and fix missing dots."""
        row = pd.Series({
            'doi': '101101/2024.123',
            'alex_doi': 'https://doi.org/10.1101/2024.123'
        })
        with patch('lib.validation.logger') as mock_logger:
            result = check_doi(row)
            assert result == 'alex_doi'
            mock_logger.warning.assert_called()
    
    def test_check_doi_integration_preprint_to_published(self):
        """Integration test: check_doi should prefer published over preprint."""
        row = pd.Series({
            'doi': '10.1101/2020.09.29.318857',
            'alex_doi': 'https://doi.org/10.1038/s41586-020-2649-2',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_doi(row)
            assert result == 'alex_doi'
    
    def test_check_doi_integration_prelights_to_published(self):
        """Integration test: check_doi with preLights DOI.
        
        Note: check_for_prelights_doi is not currently called by check_doi.
        This test shows current behavior: mismatched DOIs return None.
        """
        row = pd.Series({
            'doi': '10.1242/prelights.40438',
            'alex_doi': 'https://doi.org/10.1038/s41586-020-2649-2',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        with patch('lib.validation.logger') as mock_logger:
            result = check_doi(row)
            # Currently returns None because prelights checking is not in check_doi
            assert result is None
    
    def test_check_doi_integration_faculty_opinions_to_published(self):
        """Integration test: check_doi with Faculty Opinions DOI.
        
        Note: check_for_faculty_opinions_doi is not currently called by check_doi.
        This test shows current behavior: mismatched DOIs return None.
        """
        row = pd.Series({
            'doi': '10.3410/f.727367645.793548082',
            'alex_doi': 'https://doi.org/10.1038/s41586-020-2649-2',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        with patch('lib.validation.logger') as mock_logger:
            result = check_doi(row)
            # Currently returns None because faculty opinions checking is not in check_doi
            assert result is None
    
    def test_check_doi_case_insensitive(self):
        """Test that DOI comparison is case insensitive."""
        row = pd.Series({
            'doi': '10.1234/ABC',
            'alex_doi': 'https://doi.org/10.1234/abc'
        })
        result = check_doi(row)
        assert result == 'alex_doi'
    
    def test_check_doi_with_whitespace(self):
        """Test that extra whitespace is stripped."""
        row = pd.Series({
            'doi': '  10.1234/abc  ',
            'alex_doi': 'https://doi.org/10.1234/abc'
        })
        result = check_doi(row)
        assert result == 'alex_doi'
    
    def test_check_doi_priority_order_typo_before_preprint(self):
        """Test that typo checking happens before preprint checking."""
        # If doi has a typo but is also a preprint, typo check should catch it first
        row = pd.Series({
            'doi': '10 1101/2024.123',  # Space typo in preprint DOI
            'alex_doi': 'https://doi.org/10.1101/2024.123',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        result = check_doi(row)
        # Typo check happens before preprint check, so it returns alex_doi
        assert result == 'alex_doi'
    
    def test_check_doi_empty_string_vs_none(self):
        """Test that empty string and None are handled the same way."""
        row_empty = pd.Series({
            'doi': '',
            'alex_doi': 'https://doi.org/10.1234/abc'
        })
        row_none = pd.Series({
            'doi': None,
            'alex_doi': 'https://doi.org/10.1234/abc'
        })
        result_empty = check_doi(row_empty)
        result_none = check_doi(row_none)
        assert result_empty == result_none == 'alex_doi'
    
    def test_check_doi_mismatch_no_special_cases(self):
        """Test mismatch when no special cases apply (not preprint, not typo)."""
        row = pd.Series({
            'doi': '10.1234/abc',
            'alex_doi': 'https://doi.org/10.5678/def',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        with patch('lib.validation.logger') as mock_logger:
            result = check_doi(row)
            assert result is None
            mock_logger.warning.assert_called()
            # Check that the warning mentions mismatch
            warning_call = mock_logger.warning.call_args[0][0]
            assert 'mismatch' in warning_call.lower() or 'missing' in warning_call.lower()


class TestCheckDoiForTypos:
    """Test cases for the check_doi_for_typos function."""
    
    def test_doi_with_extra_spaces(self):
        """Test when doi has extra spaces that match alex_doi when removed."""
        row = pd.Series({
            'doi': '10.11 01/2024.123',
            'alex_doi': 'https://doi.org/10.1101/2024.123'
        })
        
        with patch('lib.validation.logger') as mock_logger:
            result = check_doi_for_typos(row)
            assert result == 'alex_doi'
            mock_logger.warning.assert_called_once()
            assert 'extra space(s)' in mock_logger.warning.call_args[0][0]
    
    def test_doi_with_missing_dot_in_suffix(self):
        """Test when doi has missing dot in suffix."""
        row = pd.Series({
            'doi': '10.1038/nature12345',
            'alex_doi': 'https://doi.org/10.1038/nature.12345'
        })
        
        with patch('lib.validation.logger') as mock_logger:
            result = check_doi_for_typos(row)
            assert result == 'alex_doi'
            mock_logger.warning.assert_called_once()
            assert 'dot placement issue' in mock_logger.warning.call_args[0][0]
    
    def test_doi_with_missing_dot_in_prefix(self):
        """Test when doi has missing dot in prefix."""
        row = pd.Series({
            'doi': '101101/2024.123',
            'alex_doi': 'https://doi.org/10.1101/2024.123'
        })
        
        with patch('lib.validation.logger') as mock_logger:
            result = check_doi_for_typos(row)
            assert result == 'alex_doi'
            mock_logger.warning.assert_called_once()
            assert 'dot placement issue' in mock_logger.warning.call_args[0][0]
    
    def test_doi_with_multiple_missing_dots(self):
        """Test when doi has multiple missing dots."""
        row = pd.Series({
            'doi': '101038/nature12345',
            'alex_doi': 'https://doi.org/10.1038/nature.12345'
        })
        
        with patch('lib.validation.logger') as mock_logger:
            result = check_doi_for_typos(row)
            assert result == 'alex_doi'
            mock_logger.warning.assert_called_once()
    
    def test_doi_with_spaces_and_missing_dots(self):
        """Test when doi has both spaces and missing dots."""
        row = pd.Series({
            'doi': '10 1038/nature 12345',
            'alex_doi': 'https://doi.org/10.1038/nature.12345'
        })
        
        with patch('lib.validation.logger') as mock_logger:
            result = check_doi_for_typos(row)
            assert result == 'alex_doi'
            mock_logger.warning.assert_called_once()
    
    def test_doi_no_typos_exact_match(self):
        """Test when doi matches alex_doi without typos."""
        row = pd.Series({
            'doi': '10.1101/2024.123',
            'alex_doi': 'https://doi.org/10.1101/2024.123'
        })
        
        result = check_doi_for_typos(row)
        # Should return None because there are no typos to fix
        # (this is a valid match case, not a typo case)
        assert result is None
    
    def test_doi_completely_different(self):
        """Test when doi is completely different from alex_doi."""
        row = pd.Series({
            'doi': '10.1234/abc',
            'alex_doi': 'https://doi.org/10.5678/def'
        })
        
        result = check_doi_for_typos(row)
        assert result is None
    
    def test_doi_empty(self):
        """Test when doi is empty."""
        row = pd.Series({
            'doi': '',
            'alex_doi': 'https://doi.org/10.1101/2024.123'
        })
        
        result = check_doi_for_typos(row)
        assert result is None
    
    def test_alex_doi_empty(self):
        """Test when alex_doi is empty."""
        row = pd.Series({
            'doi': '10.1101/2024.123',
            'alex_doi': ''
        })
        
        result = check_doi_for_typos(row)
        assert result is None
    
    def test_both_dois_empty(self):
        """Test when both DOIs are empty."""
        row = pd.Series({
            'doi': '',
            'alex_doi': ''
        })
        
        result = check_doi_for_typos(row)
        assert result is None
    
    def test_doi_with_none_values(self):
        """Test when doi values are None."""
        row = pd.Series({
            'doi': None,
            'alex_doi': None
        })
        
        result = check_doi_for_typos(row)
        assert result is None
    
    def test_doi_with_extra_spaces_between_numbers(self):
        """Test when doi has spaces between numbers in suffix."""
        row = pd.Series({
            'doi': '10.1038/s41586-021-03 819-2',
            'alex_doi': 'https://doi.org/10.1038/s41586-021-03819-2'
        })
        
        with patch('lib.validation.logger') as mock_logger:
            result = check_doi_for_typos(row)
            assert result == 'alex_doi'
            mock_logger.warning.assert_called_once()
    
    def test_doi_case_insensitive(self):
        """Test that comparison is case insensitive."""
        row = pd.Series({
            'doi': '10.1101/ABC.123',
            'alex_doi': 'https://doi.org/10.1101/abc.123'
        })
        
        result = check_doi_for_typos(row)
        # This should not return alex_doi because it's just a case difference,
        # not a space/dot typo (case normalization happens elsewhere)
        assert result is None


class TestCheckTitle:
    """Test cases for the check_title function."""
    
    def setup_method(self):
        """Set up test fixtures before each test method."""
        self.exact_match_data = {
            'title': 'The Role of AI in Science',
            'alex_title': 'The Role of AI in Science'
        }
        
        self.case_insensitive_data = {
            'title': 'The Role of AI in Science',
            'alex_title': 'THE ROLE OF AI IN SCIENCE'
        }
        
        self.alex_subset_data = {
            'title': 'The Role of AI in Science and Technology',
            'alex_title': 'The Role of AI in Science'
        }
        
        self.original_subset_data = {
            'title': 'The Role of AI in Science',
            'alex_title': 'The Role of AI in Science and Technology'
        }
        
        self.similar_data = {
            'title': 'The Role of AI in Science',
            'alex_title': 'The Role of Artificial Intelligence in Science'
        }
        
        self.different_data = {
            'title': 'The Role of AI in Science',
            'alex_title': 'Machine Learning Applications'
        }
    
    def test_check_title_exact_match(self):
        """Test exact title match."""
        result = check_title(self.exact_match_data)
        # When titles match, prefer alex_title (authoritative source)
        assert result == 'alex_title'
    
    def test_check_title_case_insensitive(self):
        """Test case-insensitive match."""
        result = check_title(self.case_insensitive_data)
        # When titles match (case-insensitive), prefer alex_title
        assert result == 'alex_title'
    
    def test_check_title_alex_subset(self):
        """Test when alex title is subset of original."""
        with patch('lib.validation.logger') as mock_logger:
            result = check_title(self.alex_subset_data)
            # When alex_title is subset, still prefer alex_title
            assert result == 'alex_title'
            mock_logger.warning.assert_called_once()
    
    def test_check_title_original_subset(self):
        """Test when original title is subset of alex."""
        with patch('lib.validation.logger') as mock_logger:
            result = check_title(self.original_subset_data)
            assert result == 'alex_title'
            mock_logger.warning.assert_called_once()
    
    @patch('lib.validation.fuzz.ratio')
    @patch('lib.validation.MIN_TITLE_SIMILARITY_RATIO', 80)
    def test_check_title_similar_above_threshold(self, mock_fuzz_ratio):
        """Test fuzzy matching above threshold."""
        mock_fuzz_ratio.return_value = 85
        
        with patch('lib.validation.logger') as mock_logger:
            result = check_title(self.similar_data)
            # When fuzzy match is above threshold, prefer alex_title
            assert result == 'alex_title'
            mock_logger.warning.assert_called_once()
    
    @patch('lib.validation.fuzz.ratio')
    @patch('lib.validation.MIN_TITLE_SIMILARITY_RATIO', 80)
    def test_check_title_similar_below_threshold(self, mock_fuzz_ratio):
        """Test fuzzy matching below threshold."""
        mock_fuzz_ratio.return_value = 75
        
        with patch('lib.validation.logger') as mock_logger:
            result = check_title(self.different_data)
            assert result is None
            mock_logger.warning.assert_called_once()


class TestCheckForPreprintDoi:
    """Test cases for the check_for_preprint_doi function."""
    
    def test_doi_is_preprint_alex_is_not(self):
        """Test when doi is a bioRxiv preprint and alex_doi is regular."""
        row = pd.Series({
            'doi': 'https://doi.org/10.1101/2020.09.29.318857',
            'alex_doi': 'https://doi.org/10.1038/s41586-020-2649-2',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_preprint_doi(row)
            assert result == 'alex_doi'
    
    def test_alex_doi_is_preprint_doi_is_not(self):
        """Test when alex_doi is bioRxiv preprint and doi is regular."""
        row = pd.Series({
            'doi': 'https://doi.org/10.1038/s41586-020-2649-2',
            'alex_doi': 'https://doi.org/10.1101/2020.09.29.318857',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_preprint_doi(row)
            assert result == 'doi'
    
    def test_both_are_preprints(self):
        """Test when both DOIs are bioRxiv preprints."""
        row = pd.Series({
            'doi': 'https://doi.org/10.1101/2020.09.29.318857',
            'alex_doi': 'https://doi.org/10.1101/2021.05.15.444321',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_preprint_doi(row)
            assert result is None
    
    def test_neither_is_preprint(self):
        """Test when neither DOI is a bioRxiv preprint."""
        row = pd.Series({
            'doi': 'https://doi.org/10.1038/s41586-020-2649-2',
            'alex_doi': 'https://doi.org/10.1126/science.abc1234',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_preprint_doi(row)
            assert result is None
    
    def test_title_check_fails(self):
        """Test when check_title returns None."""
        row = pd.Series({
            'doi': 'https://doi.org/10.1101/2020.09.29.318857',
            'alex_doi': 'https://doi.org/10.1038/s41586-020-2649-2',
            'title': 'Test Title',
            'alex_title': 'Different Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = None
            result = check_for_preprint_doi(row)
            assert result is None
    
    def test_alex_doi_empty(self):
        """Test when alex_doi is empty."""
        row = pd.Series({
            'doi': 'https://doi.org/10.1101/2020.09.29.318857',
            'alex_doi': '',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_preprint_doi(row)
            assert result is None
    
    def test_doi_empty(self):
        """Test when doi is empty."""
        row = pd.Series({
            'doi': '',
            'alex_doi': 'https://doi.org/10.1101/2020.09.29.318857',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_preprint_doi(row)
            assert result is None


class TestCheckForPrelightsDoi:
    """Test cases for the check_for_prelights_doi function."""
    
    def test_doi_is_prelights_alex_is_not(self):
        """Test when doi is a preLights DOI and alex_doi is a regular DOI."""
        row = pd.Series({
            'doi': 'https://doi.org/10.1242/prelights.40438',
            'alex_doi': 'https://doi.org/10.1101/2025.04.10.588088',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_prelights_doi(row)
            assert result == 'alex_doi'
    
    def test_alex_doi_is_prelights_doi_is_not(self):
        """Test when alex_doi is a preLights DOI and doi is a regular DOI."""
        row = pd.Series({
            'doi': 'https://doi.org/10.1101/2025.04.10.588088',
            'alex_doi': 'https://doi.org/10.1242/prelights.40438',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_prelights_doi(row)
            assert result == 'doi'
    
    def test_both_are_prelights(self):
        """Test when both DOIs are preLights DOIs."""
        row = pd.Series({
            'doi': 'https://doi.org/10.1242/prelights.40438',
            'alex_doi': 'https://doi.org/10.1242/prelights.12345',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_prelights_doi(row)
            assert result is None
    
    def test_neither_is_prelights(self):
        """Test when neither DOI is a preLights DOI."""
        row = pd.Series({
            'doi': 'https://doi.org/10.1038/s41586-020-2649-2',
            'alex_doi': 'https://doi.org/10.1126/science.abc1234',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_prelights_doi(row)
            assert result is None
    
    def test_title_check_fails(self):
        """Test when check_title returns None."""
        row = pd.Series({
            'doi': 'https://doi.org/10.1242/prelights.40438',
            'alex_doi': 'https://doi.org/10.1101/2025.04.10.588088',
            'title': 'Test Title',
            'alex_title': 'Different Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = None
            result = check_for_prelights_doi(row)
            assert result is None
    
    def test_alex_doi_empty(self):
        """Test when alex_doi is empty."""
        row = pd.Series({
            'doi': 'https://doi.org/10.1242/prelights.40438',
            'alex_doi': '',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_prelights_doi(row)
            assert result is None
    
    def test_doi_empty(self):
        """Test when doi is empty."""
        row = pd.Series({
            'doi': '',
            'alex_doi': 'https://doi.org/10.1242/prelights.40438',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_prelights_doi(row)
            assert result is None


class TestCheckForFacultyOpinionsDoi:
    """Test cases for the check_for_faculty_opinions_doi function."""
    
    def test_doi_is_faculty_opinions_alex_is_not(self):
        """Test when doi is Faculty Opinions DOI and alex_doi is regular."""
        row = pd.Series({
            'doi': 'https://doi.org/10.3410/f.727367645.793548082',
            'alex_doi': 'https://doi.org/10.1038/s41586-020-2649-2',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_faculty_opinions_doi(row)
            assert result == 'alex_doi'
    
    def test_alex_doi_is_faculty_opinions_doi_is_not(self):
        """Test when alex_doi is Faculty Opinions DOI and doi is regular."""
        row = pd.Series({
            'doi': 'https://doi.org/10.1038/s41586-020-2649-2',
            'alex_doi': 'https://doi.org/10.3410/f.727367645.793548082',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_faculty_opinions_doi(row)
            assert result == 'doi'
    
    def test_both_are_faculty_opinions(self):
        """Test when both DOIs are Faculty Opinions DOIs."""
        row = pd.Series({
            'doi': 'https://doi.org/10.3410/f.727367645.793548082',
            'alex_doi': 'https://doi.org/10.3410/f.123456789.987654321',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_faculty_opinions_doi(row)
            assert result is None
    
    def test_neither_is_faculty_opinions(self):
        """Test when neither DOI is a Faculty Opinions DOI."""
        row = pd.Series({
            'doi': 'https://doi.org/10.1038/s41586-020-2649-2',
            'alex_doi': 'https://doi.org/10.1126/science.abc1234',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_faculty_opinions_doi(row)
            assert result is None
    
    def test_title_check_fails(self):
        """Test when check_title returns None."""
        row = pd.Series({
            'doi': 'https://doi.org/10.3410/f.727367645.793548082',
            'alex_doi': 'https://doi.org/10.1038/s41586-020-2649-2',
            'title': 'Test Title',
            'alex_title': 'Different Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = None
            result = check_for_faculty_opinions_doi(row)
            assert result is None
    
    def test_alex_doi_empty(self):
        """Test when alex_doi is empty."""
        row = pd.Series({
            'doi': 'https://doi.org/10.3410/f.727367645.793548082',
            'alex_doi': '',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_faculty_opinions_doi(row)
            assert result is None
    
    def test_doi_empty(self):
        """Test when doi is empty."""
        row = pd.Series({
            'doi': '',
            'alex_doi': 'https://doi.org/10.3410/f.727367645.793548082',
            'title': 'Test Title',
            'alex_title': 'Test Title'
        })
        
        with patch('lib.validation.check_title') as mock_check_title:
            mock_check_title.return_value = 'alex_title'
            result = check_for_faculty_opinions_doi(row)
            assert result is None



