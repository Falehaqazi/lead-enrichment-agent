from enricher.cleaner import Link
from enricher.discovery import guessed_urls, pick_subpages


def test_picks_one_of_each_kind_and_skips_junk():
    links = [
        Link("https://x.test/blog/our-team-offsite", "Our team offsite"),
        Link("https://x.test/login", "Log in"),
        Link("https://x.test/pricing", "Pricing"),
        Link("https://x.test/company/about", "About"),
        Link("https://x.test/contact-sales", "Talk to sales"),
        Link("https://x.test/company/leadership", "Leadership"),
        Link("https://x.test/de/about", "Über uns"),
        Link("https://x.test/whitepaper.pdf", "About our security"),
    ]
    chosen, covered = pick_subpages(links, budget=4)
    assert chosen[0] == "https://x.test/company/leadership"
    assert set(chosen) == {
        "https://x.test/company/leadership",
        "https://x.test/company/about",
        "https://x.test/contact-sales",
        "https://x.test/pricing",
    }
    assert covered == {"team", "about", "contact", "pricing"}


def test_budget_is_respected():
    links = [Link(f"https://x.test/about-{i}", "About") for i in range(10)]
    chosen, _ = pick_subpages(links, budget=2)
    assert len(chosen) == 2


def test_guesses_only_missing_groups():
    urls = guessed_urls("https://x.test", {"about", "pricing"})
    assert urls == ["https://x.test/team", "https://x.test/contact"]
