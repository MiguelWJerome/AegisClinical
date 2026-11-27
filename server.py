from fastapi import FastAPI
from pydantic import BaseModel

import re
import spacy

# 1. Initialize NLP pipeline and compiled patterns
nlp = spacy.load("en_core_web_sm")
SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHI_LABELS = {"PERSON", "DATE", "GPE", "ORG"}

def redact_phi(text: str) -> str:
    doc = nlp(text)
    redacted = text
    # Traverse in reverse to maintain valid character offsets
    for ent in reversed(doc.ents):
        if ent.label_ in PHI_LABELS:
            redacted = (
                redacted[:ent.start_char]
                + f"[REDACTED_{ent.label_}]"
                + redacted[ent.end_char:]
            )
    return SSN_PATTERN.sub("[REDACTED_SSN]", redacted)


# 2. Schema definitions and API routes
class NotePayload(BaseModel):
    note: str

class RedactResponse(BaseModel):
    original: str
    redacted: str

app = FastAPI(title="AegisClinical PHI Redaction Service")

@app.post("/redact", response_model=RedactResponse)
def redact_endpoint(payload: NotePayload):
    return RedactResponse(
        original=payload.note,
        redacted=redact_phi(payload.note),
    )
