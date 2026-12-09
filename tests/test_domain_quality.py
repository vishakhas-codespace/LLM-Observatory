from app.services.domain_quality import domain_quality


def test_wikipedia_keeps_old_score():
    assert domain_quality("en.wikipedia.org") == 0.7


def test_institutional_high():
    assert domain_quality("www.nih.gov") >= 0.9
    assert domain_quality("https://mit.edu/page") >= 0.9


def test_user_generated_low():
    assert domain_quality("www.reddit.com") < 0.4


def test_unknown_default_and_empty():
    assert domain_quality("random-site.xyz") == 0.5
    assert domain_quality("") == 0.5


def test_accepts_full_url():
    assert domain_quality("https://www.bbc.co.uk/news/x") == domain_quality("bbc.co.uk")
