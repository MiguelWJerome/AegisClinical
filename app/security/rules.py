"""
HIPAA Safe Harbor PHI Detection Rules & Patterns
Defines regex patterns and categories to sanitize Protected Health Information (PHI).
"""

import re
from typing import Dict, Pattern

# Regular expressions for clinical identifiers and HIPAA Safe Harbor categories
PHI_PATTERNS: Dict[str, Pattern] = {
    # Social Security Numbers (e.g., 000-00-0000 or 000 00 0000)
    "SSN": re.compile(
        r"\b(?!000|666|9\d{2})\d{3}[- ]?(?!00)\d{2}[- ]?(?!0000)\d{4}\b"
    ),

    # Phone & Fax Numbers (US/International standard formats)
    "PHONE": re.compile(
        r"(?:\+?1[-. ]?)?\(?([0-9]{3})\)?[-. ]?([0-9]{3})[-. ]?([0-9]{4})(?:\s*(?:ext|x|ext\.)\s*\d+)?"
    ),

    # Email Addresses
    "EMAIL": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b"
    ),

    # Medical Record Numbers (MRN) and Patient IDs
    "MRN": re.compile(
        r"(?i)\b(?:mrn|med(?:ical)?\s*rec(?:ord)?(?:\s*no|\s*#)?|patient\s*id|acct\s*#|chart\s*#)[\s:#]+([A-Z0-9-]{4,15})\b"
    ),

    # Date of Birth (DOB) explicit patterns
    "DOB": re.compile(
        r"(?i)\b(?:dob|d\.o\.b\.|date\s+of\s+birth)[\s:#]+(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\w+\s+\d{1,2},?\s+\d{4})\b"
    ),

    # Clinical Dates (e.g., 01/15/2024, 2024-01-15, January 15, 2024)
    "DATE": re.compile(
        r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4})\b"
    ),

    # ZIP Codes (US 5-digit and ZIP+4)
    "ZIP_CODE": re.compile(
        r"\b\d{5}(?:-\d{4})?\b"
    ),

    # IP Addresses (IPv4)
    "IP_ADDRESS": re.compile(
        r"\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b"
    ),

    # URLs
    "URL": re.compile(
        r"https?://(?:www\.)?[-a-zA-Z0-9@:%._+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b[-a-zA-Z0-9()@:%_+.~#?&/=]*"
    ),

    # Common Clinical Title + Name patterns (Heuristic fallback)
    "HEURISTIC_NAME": re.compile(
        r"(?i)\b(?:patient(?:\s+name)?|subject|physician|dr\.|doctor|nurse)[\s:#]+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b"
    ),
}

# Replacement token formatting
TAG_FORMAT = "[REDACTED_{category}]"
