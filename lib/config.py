"""
Configuration settings for the AI tools module.
"""

# OpenAI Configuration
OPENAI_MODEL_NAME = "gpt-4o-2024-08-06"

# OpenAlex Configuration
EMAIL = "thomas.lemberger@embo.org"

# Logging Configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# Data Loading Configuration
COLUMN_MAPPING = {
    "_kpln__ID": "source_row_id",
    "ELC_ElectionType__lxt": "election_type",
    "ELC_ElectionYear__lxn": "election_year",
    "elc_joi_PSUB__Person#Candidate::_kpln__ID": "embo_person_id",
    "elc_joi_PSUB__Person#Candidate::PS_LastName": "last_name",
    "elc_joi_PSUB__Person#Candidate::PS_FirstNamePlusInitials": "first_name_plus_initials",
    "PUBLICATIONS": "publications_blob",
    "elc_joi_PSUB__Person#Candidate::SC_ML_OfficialKeywords": "official_keywords",
}

# from https://api.openalex.org/works?group_by=type
ALLOWED_PUBLICATION_TYPES = [
    "article",
    # "book-chapter",
    # "dataset",
    "preprint",
    # "dissertation",
    # "book",
    "review",
    # "paratext",
    # "libguides",
    # "other",
    "letter",
    # "reference-entry",
    # "report",
    # "peer-review",
    # "editorial",
    # "erratum",
    # "standard",
    # "grant",
    # "supplementary-materials",
    # "retraction"
]

# Publication Parsing Configuration
PUBLICATION_PARSING_PROMPT_TEMPLATE = """
Parse the following publication list and return the results as JSON. Extract each publication with these fields:
- title: The complete title of the paper
- authors: All authors separated by semicolons (;)
- year: Publication year as integer
- journal: Journal name
- identifier: DOI if present
- raw_text: The original text for this publication

Raw publication text:
{raw_publications}

Instructions:
- Only include information that is present in the raw publication text
- If the publications are provided as numbered list, remove the number from the title
- Do not make up information or invent titles
- When returning a title, make sure it is in the raw publication text
- Make sure that the string you return as the title does NOT contain the list of authors, but only the title.
- Include all authors you can identify separated by ;
- Extract DOI if present (format: 10.xxxx/xxxx)
- Include the year if identifiable
- Be conservative - if unsure about a field, leave it blank
- Each publication should be a separate object
- Return the results in JSON format


Example of raw publication text:
"1. Morse PT, Pérez-Mejías G, Wan J, Turner AA, Márquez I, Kalpage HA, …, DÍAZ-MORENO I*, Hüttemann M* (2023). Cytochrome c Lysine Acetylation Regulates Cellular Respiration and Cell Death in Ischemic Skeletal Muscle. Nat Comm (2023) 14(1), 4166. doi 10.1038/s41467-023-39820-8
2. González-Arzola K, Díaz-Quintana A, Bernardo-García N, Martínez-Fábregas J, Rivero-Rodríguez F, Casado-Combreras MÁ, …, De la Rosa MA*, DIAZ-MORENO I* (2022). Nucleus-Translocated Mitochondrial Cytochrome c Liberates Nucleophosmin-Sequestered ARF Tumor Suppressor by Changing Nucleolar Liquid-Liquid Phase Separation. Nat Struct & Mol Biol 29(10), 1024-1036. doi 10.1038/s41594-022-00842-3"

Expected JSON structure based on the above raw publication text:
{{
  "publications": [
    {{
      "title": "Cytochrome c Lysine Acetylation Regulates Cellular Respiration and Cell Death in Ischemic Skeletal Muscle,
      "authors": "Morse PT; Pérez-Mejías G; Wan J; Turner AA; Márquez I; Kalpage HA; …; Hüttemann M",
      "year": 2023,
      "journal": "Nat Comm ",
      "doi": "10.1038/s41467-023-39820-8",
      "raw_text": "1. Morse PT, Pérez-Mejías G, Wan J, Turner AA, Márquez I, Kalpage HA, …, DÍAZ-MORENO I*, Hüttemann M* (2023). Cytochrome c Lysine Acetylation Regulates Cellular Respiration and Cell Death in Ischemic Skeletal Muscle. Nat Comm (2023) 14(1), 4166. doi 10.1038/s41467-023-39820-8"
    }},
    {{
      "title": "Nucleus-Translocated Mitochondrial Cytochrome c Liberates Nucleophosmin-Sequestered ARF Tumor Suppressor by Changing Nucleolar Liquid-Liquid Phase Separation",
      "authors": "González-Arzola K; Díaz-Quintana A; Bernardo-García N; Martínez-Fábregas J; Rivero-Rodríguez F; Casado-Combreras MÁ; …; De la Rosa MA*; DIAZ-MORENO I*",
      "year": 2022,
      "journal": "Nat Struct & Mol Biol",
      "doi": "10.1038/s41594-022-00842-3",
      "raw_text": "2. González-Arzola K, Díaz-Quintana A, Bernardo-García N, Martínez-Fábregas J, Rivero-Rodríguez F, Casado-Combreras MÁ, …, De la Rosa MA*, DIAZ-MORENO I* (2022). Nucleus-Translocated Mitochondrial Cytochrome c Liberates Nucleophosmin-Sequestered ARF Tumor Suppressor by Changing Nucleolar Liquid-Liquid Phase Separation. Nat Struct & Mol Biol 29(10), 1024-1036. doi 10.1038/s41594-022-00842-3"
    }}
  ]
}}
"""

PUBLICATION_PARSING_RESPONSE_FORMAT = {
  "format": {
      "type": "json_schema",
      "name": "publication_parsing",
      "schema": {
          "type": "object",
          "properties": {
              "publications": {
                  "type": "array",
                  "items": {
                      "type": "object",
                      "properties": {
                          "title": {
                              "type": "string",
                              "description": "The complete title of the paper"
                          },
                          "authors": {
                              "type": "string",
                              "description": "All authors separated by semicolons (;)"
                          },
                          "year": {
                              "type": ["integer", "null"],
                              "description": "Publication year as integer"
                          },
                          "journal": {
                              "type": ["string", "null"],
                              "description": "Journal name"
                          },
                          "doi": {
                              "type": ["string", "null"],
                              "description": "DOI if present (format: 10.xxxx/xxxx)"
                          },
                          "raw_text": {
                              "type": "string",
                              "description": "The original text for this publication"
                          }
                      },
                      "required": ["title", "authors", "year", "journal", "doi", "raw_text"],
                      "additionalProperties": False
                  }
              }
          },
          "required": ["publications"],
          "additionalProperties": False
      },
      "strict": True
  }
}

MIN_TITLE_SIMILARITY_RATIO = 80

# Web Search Configuration
WEB_SEARCH_PROMPT_TEMPLATE = """You are searching the web for the scientific article with the title "{title}". 

Search the web to find this specific article and return the following information:
- title: The exact title of the article
- journal: The name of the journal where it was published
- doi: The DOI (Digital Object Identifier) of the article

If you cannot find the exact article, return null values for all fields.
Be precise and only return information for the exact article title provided."""

WEB_SEARCH_RESPONSE_FORMAT = {
    "format": {
        "type": "json_schema",
        "name": "web_search_results",
        "schema": {
            "type": "object",
            "properties": {
                "title": {
                    "type": ["string", "null"],
                    "description": "The exact title of the scientific article"
                },
                "journal": {
                    "type": ["string", "null"],
                    "description": "The name of the journal where the article was published"
                },
                "doi": {
                    "type": ["string", "null"],
                    "description": "The DOI (Digital Object Identifier) of the article"
                }
            },
            "required": ["title", "journal", "doi"],
            "additionalProperties": False
        },
        "strict": True
    }
}
