from datetime import datetime, timezone

HIGH_DOMAINS = ("who.int", "nih.gov", "nasa.gov", "britannica.com", "nature.com", "reuters.com", "apnews.com")
MEDIUM_DOMAINS = ("wikipedia.org", "bbc.com", "bbc.co.uk", "nytimes.com", "theguardian.com")
LOW_DOMAINS = ("reddit.com", "quora.com", "medium.com", "blogspot.com", "wordpress.com", "facebook.com", "x.com")


def score_source(domain: str, published_date: datetime | None = None) -> float:
    d = domain.lower()

    if d.endswith((".gov", ".edu", ".gov.in", ".ac.in")) or d.endswith(HIGH_DOMAINS):
        score = 0.9
    elif d.endswith(MEDIUM_DOMAINS):
        score = 0.7
    elif d.endswith(LOW_DOMAINS):
        score = 0.3
    else:
        score = 0.5

    # slight penalty for old sources (recency matters for time-sensitive claims)
    if published_date:
        age_years = (datetime.now(timezone.utc) - published_date).days / 365
        if age_years > 5:
            score -= 0.1

    return round(max(0.0, min(1.0, score)), 2)