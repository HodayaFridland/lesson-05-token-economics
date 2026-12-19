"""Model routing: which model answers which question.

Two strategies (research/configs.py chooses between them):

- route(question): a router. Decides BEFORE running, from the question alone, and runs one model.
  It may not look at the dataset's metadata (category, answerable): in production nobody labels the questions.
- needs_escalation(result): a cascade. The cheap model answers first; cheap checks in code decide whether the answer
  is good enough, and if not, the same question runs again on the stronger model. A cascade pays twice for every
  question it escalates, so the checks must be cheap and must not escalate too often.

The checks may use what the run recorded (result["citations"], result["fetched"], result["report"]), never the
expected answer: in production there is none.
"""
import re

from research.corpus import corpus
from research.llm import GAP, split_parts
from research.pricing import HAIKU, SONNET

def route(question: str) -> str:
    q = question.lower()

    # Haiku התקשה בשאלות מרובות חלקים ובמחירים שבהם צריך להבחין בין מסמכים ישנים לעדכניים.
    if len(split_parts(question)) > 1:
        return SONNET

    harder_signals = (
        "מחיר", "מחירון", "עולה", "עלות",
        "בתוקף", "כיום", "היום", "עדכני", "השתנה",
        "בין", "לעומת", "השוואה",
    )
    if any(signal in q for signal in harder_signals) or re.search(r"20\d{2}", q):
        return SONNET

    return HAIKU

def needs_escalation(result: dict) -> tuple[bool, str]:
    question = result["question"]
    report = result["report"]
    fetched = set(result["fetched"])
    question_years = set(re.findall(r"20\d{2}", question))

    for citation in result["citations"]:
        doc_id = citation["doc_id"]
        doc = corpus().docs.get(doc_id)

        if doc is None:
            return True, f"citation refers to an unknown document: {doc_id}"

        if doc_id not in fetched:
            return True, f"cited document was not fetched: {doc_id}"

        if doc.status == "superseded":
            doc_years = set(re.findall(r"20\d{2}", f"{doc.id} {doc.title}"))
            if not question_years.intersection(doc_years):
                return True, f"cited document is superseded: {doc_id}"

    parts = split_parts(question)
    body = report.partition("מקורות:")[0]
    cited_claims = len(re.findall(r"\[\d+\]", body))
    explicit_gaps = body.count(GAP)

    if len(parts) > 1 and cited_claims + explicit_gaps < len(parts):
        return True, "the answer appears to miss part of a multi-part question"

    return False, ""
