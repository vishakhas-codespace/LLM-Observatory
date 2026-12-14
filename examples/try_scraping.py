"""See web scraping work on one claim: which websites were found and what was read from each.

Run from the project folder (uses SEARCH_PROVIDER and SEARCH_API_KEY from .env; keys are never printed):
    python -m examples.try_scraping "Michael Collins walked on the Moon during Apollo 11"
"""
import sys
import textwrap

from dotenv import load_dotenv

from app.schemas.models import Claim
from app.services import page_scraper, retrieval


def main() -> None:
    load_dotenv(override=True)
    claim_text = " ".join(sys.argv[1:]) or "Michael Collins walked on the Moon during Apollo 11"
    print(f"Claim: {claim_text}\n")
    evidence = retrieval.retrieve_evidence([Claim(id="c1", text=claim_text, checkable=True)])
    if not evidence:
        print("No evidence found. Check SEARCH_PROVIDER / SEARCH_API_KEY in .env and your internet connection.")
        return
    for i, e in enumerate(evidence, 1):
        how = {"page": "scraped from the page", "snippet": "search snippet (page not scraped)"}.get(
            e.extraction or "", "Wikipedia article")
        print(f"{i}. {e.domain}  | quality {e.quality:.2f} | {how}")
        print(f"   {e.url}")
        print(textwrap.indent(textwrap.fill(e.snippet[:500], 96), "   "), "\n")
    print("Scraper stats:", page_scraper.scrape_stats)


if __name__ == "__main__":
    main()
