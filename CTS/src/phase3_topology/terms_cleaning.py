"""Term Canonicalization and Layer Filtering for Forensic Atlas.

Contract:
- Output must match: ^[a-z0-9]+([_-][a-z0-9]+)*$
- No leading/trailing _ or -
- Length >= 3 (except allowlist: vr, ar, ai, hci, xai, ui, ux)
- Brackets/punctuation = bug (returns None)
"""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

# ============================================================
# Constants
# ============================================================

VALID_TERM = re.compile(r"^[a-z0-9]+([_-][a-z0-9]+)*$")

# Short terms that are valid concepts
SHORT_ALLOWLIST = {"vr", "ar", "ai", "hci", "xai", "ui", "ux", "ml", "ir", "mr", "xr", "cv", "nlp"}

# Alias map: variant -> canonical form
ALIAS = {
    # HMD variants
    "hmds": "hmd",
    "head-mounted": "hmd",
    "head_mounted": "hmd",
    "head-mounted_display": "hmd",
    "head-mounted_displays": "hmd",
    # PDA variants
    "pdas": "pda",
    # IMU variants
    "imus": "imu",
    "inertial_measurement_unit": "imu",
    # HAR variants
    "human_activity_recognition": "har",
    "activity_recognition": "har",
    # Common plurals
    "smartphones": "smartphone",
    "tablets": "tablet",
    "controllers": "controller",
    "gestures": "gesture",
    "interfaces": "interface",
    "users": "user",
    "participants": "participant",
    "interactions": "interaction",
    "applications": "application",
    "devices": "device",
    "sensors": "sensor",
    "displays": "display",
    "systems": "system",
    "models": "model",
    "algorithms": "algorithm",
    "datasets": "dataset",
    "studies": "study",
    "interviews": "interview",
    "surveys": "survey",
    "experiments": "experiment",
    # LLM variants
    "llms": "llm",
    "large_language_model": "llm",
    "large_language_models": "llm",
    # VR/AR/MR
    "virtual_reality": "vr",
    "augmented_reality": "ar",
    "mixed_reality": "mr",
    "extended_reality": "xr",
}

# Words that should NOT be singularized (end in 's' but are not plural)
SINGULAR_EXCEPTIONS = {
    "bias", "glass", "analysis", "basis", "axis", "thesis", "synthesis",
    "diagnosis", "hypothesis", "emphasis", "crisis", "stress", "process",
    "progress", "success", "access", "address", "express", "compass",
    "canvas", "status", "corpus", "focus", "radius", "virus", "bonus",
    "cactus", "campus", "census", "circus", "citrus", "consensus",
    "apparatus", "stimulus", "syllabus", "minus", "plus", "bus", "gas",
    "news", "physics", "politics", "economics", "ethics", "graphics",
    "statistics", "mathematics", "dynamics", "robotics", "haptics",
    "acoustics", "optics", "semantics", "logistics", "analytics",
}

# Method layer terms (excluded from topology)
LAYER_METHOD = {
    "study", "interview", "survey", "evaluation", "dataset", "algorithm",
    "model", "baseline", "participant", "recruited", "method", "approach",
    "technique", "framework", "system", "analysis", "experiment", "trial",
    "condition", "task", "session", "procedure", "protocol", "metric",
    "measure", "result", "finding", "observation", "conclusion",
    "svm", "cnn", "rnn", "lstm", "transformer", "bert", "gpt",
    "regression", "classification", "clustering", "neural_network",
    "machine_learning", "deep_learning", "supervised", "unsupervised",
    "semi-supervised", "semi_supervised", "reinforcement_learning", "cross-validation",
}

# Context layer terms (excluded from topology)
LAYER_CONTEXT = {
    "online", "offline", "community", "workplace", "platform", "social_media",
    "website", "application", "environment", "setting", "context", "scenario",
    "situation", "domain", "field", "area", "space", "location", "place",
    "home", "office", "school", "hospital", "university", "laboratory",
    "indoor", "outdoor", "public", "private", "urban", "rural",
}

# Generic stopwords (always excluded)
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was",
    "were", "been", "being", "have", "has", "had", "having", "does",
    "did", "doing", "will", "would", "could", "should", "may", "might",
    "must", "shall", "can", "need", "use", "used", "using", "based",
    "based_on", "such", "such_as", "including", "include", "includes",
    "also", "however", "therefore", "thus", "hence", "although", "though",
    "while", "whereas", "because", "since", "when", "where", "which",
    "what", "how", "why", "who", "whom", "whose", "whether", "either",
    "neither", "both", "each", "every", "all", "any", "some", "many",
    "much", "more", "most", "less", "least", "few", "several", "other",
    "another", "same", "different", "new", "old", "first", "last",
    "next", "previous", "current", "recent", "future", "past", "present",
    "high", "low", "good", "bad", "better", "best", "worse", "worst",
    "large", "small", "big", "little", "long", "short", "wide", "narrow",
    "etc", "e.g", "i.e", "et_al", "fig", "figure", "table", "section",
}


# ============================================================
# Audit Report
# ============================================================

@dataclass
class CanonicalizeReport:
    """Tracks canonicalization outcomes for audit."""
    total_input: int = 0
    valid_output: int = 0
    invalid_regex: int = 0
    too_short: int = 0
    method_layer: int = 0
    context_layer: int = 0
    stopword: int = 0
    alias_applied: int = 0
    dropped_terms: list = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {
            "total_input": self.total_input,
            "valid_output": self.valid_output,
            "invalid_regex": self.invalid_regex,
            "too_short": self.too_short,
            "method_layer": self.method_layer,
            "context_layer": self.context_layer,
            "stopword": self.stopword,
            "alias_applied": self.alias_applied,
            "drop_rate": f"{(1 - self.valid_output / max(1, self.total_input)) * 100:.1f}%",
            "sample_dropped": self.dropped_terms[:50],
        }


# ============================================================
# Core Functions
# ============================================================

def safe_singularize(term: str) -> str:
    """Conservative singularization: only strip trailing 's' with exceptions."""
    if term in SINGULAR_EXCEPTIONS:
        return term
    if term.endswith("ies") and len(term) > 4:
        # studies -> study, but not "ies" alone
        return term[:-3] + "y"
    if term.endswith("es") and len(term) > 3:
        # boxes -> box, but careful with "es" endings
        base = term[:-2]
        if base.endswith(("ch", "sh", "ss", "x", "z")):
            return base
        # Otherwise don't strip -es (could be valid: "processes" handled by exceptions)
    if term.endswith("s") and len(term) > 3 and not term.endswith("ss"):
        # Simple plural: cats -> cat
        return term[:-1]
    return term


def canonicalize_term(term: str, report: Optional[CanonicalizeReport] = None) -> Optional[str]:
    """Canonicalize a term to a clean, consistent form.
    
    Returns None if term fails validation (garbage, method, context, stopword).
    """
    if report:
        report.total_input += 1
    
    # 1. Normalize unicode and lowercase
    t = unicodedata.normalize("NFKC", term).lower().strip()
    
    # 2. Strip punctuation and brackets
    t = re.sub(r"[(){}\[\]\"'.,;:!?@#$%^&*+=|\\<>/~`]", "", t)
    
    # 3. Normalize separators
    t = t.replace("/", "_").replace(" ", "_").replace("-", "_")
    t = re.sub(r"_+", "_", t)  # Collapse multiple underscores
    t = t.strip("_")
    
    # 4. Apply alias map (before singularize)
    if t in ALIAS:
        t = ALIAS[t]
        if report:
            report.alias_applied += 1
    
    # 5. Safe singularize
    t = safe_singularize(t)
    
    # 6. Re-apply alias (after singularize, in case singular form is aliased)
    if t in ALIAS:
        t = ALIAS[t]
    
    # 7. Validate format
    if not VALID_TERM.match(t):
        if report:
            report.invalid_regex += 1
            report.dropped_terms.append(f"regex:{term}->{t}")
        return None
    
    # 8. Check length
    if len(t) < 3 and t not in SHORT_ALLOWLIST:
        if report:
            report.too_short += 1
            report.dropped_terms.append(f"short:{t}")
        return None
    
    # 9. Check stopwords
    if t in STOPWORDS:
        if report:
            report.stopword += 1
        return None
    
    if report:
        report.valid_output += 1
    
    return t


def filter_layer(term: str) -> str:
    """Classify a canonicalized term into a layer.
    
    Returns: "concept" | "method" | "context"
    """
    if term in LAYER_METHOD:
        return "method"
    if term in LAYER_CONTEXT:
        return "context"
    return "concept"


def is_concept(term: str) -> bool:
    """Check if term belongs to concept layer (valid for topology)."""
    return filter_layer(term) == "concept"


def canonicalize_terms(
    terms: list[str],
    concept_only: bool = True,
) -> tuple[list[str], CanonicalizeReport]:
    """Canonicalize a list of terms with full audit report.
    
    Args:
        terms: Raw input terms
        concept_only: If True, filter to concept layer only
        
    Returns:
        (cleaned_terms, report)
    """
    report = CanonicalizeReport()
    result = []
    
    for term in terms:
        canonical = canonicalize_term(term, report)
        if canonical is None:
            continue
        
        layer = filter_layer(canonical)
        if concept_only and layer != "concept":
            if layer == "method":
                report.method_layer += 1
            else:
                report.context_layer += 1
            report.dropped_terms.append(f"{layer}:{canonical}")
            continue
        
        result.append(canonical)
    
    return result, report


# ============================================================
# Testing
# ============================================================

if __name__ == "__main__":
    test_cases = [
        "(hmd).",          # -> hmd
        "hmds",            # -> hmd
        "(s",              # -> None (invalid)
        "head-mounted",    # -> hmd
        "psychotherapeutic",  # -> psychotherapeutic
        "controllers'",    # -> controller
        "(hmds),",         # -> hmd
        "pdas",            # -> pda
        "irc",             # -> irc (valid 3-letter)
        "svm",             # -> None (method layer)
        "online",          # -> None (context layer)
        "VR",              # -> vr
        "the",             # -> None (stopword)
        "user-independent", # -> user_independent
        "semi-supervised", # -> None (method layer)
    ]
    
    print("=== Canonicalization Test ===")
    for term in test_cases:
        result = canonicalize_term(term)
        layer = filter_layer(result) if result else "N/A"
        print(f"  {term:25} -> {str(result):20} [{layer}]")
