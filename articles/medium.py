from __future__ import annotations

import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ARTICLES_FILE = Path("articles/articles.txt")
OUTPUT_DIR = Path("articles")
FREEDIUM_PREFIX = "https://freedium-mirror.cfd/"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "untitled"


def unique_output_path(base_slug: str) -> Path:
    output_path = OUTPUT_DIR / f"{base_slug}.txt"
    if not output_path.exists():
        return output_path

    index = 2
    while True:
        candidate = OUTPUT_DIR / f"{base_slug}-{index}.txt"
        if not candidate.exists():
            return candidate
        index += 1


def extract_article_text(soup: BeautifulSoup) -> str:
    article = soup.find("article")
    if article:
        blocks = article.find_all(["p", "h2", "h3", "li"])
    else:
        blocks = soup.find_all("p")

    lines = []
    for block in blocks:
        text = " ".join(block.get_text(" ", strip=True).split())
        if text:
            lines.append(text)

    return "\n\n".join(lines)


def scrape_article(original_url: str) -> tuple[str, str, str]:
    original_url = original_url.strip()
    mirror_url = f"{FREEDIUM_PREFIX}{original_url}"

    response = requests.get(
        mirror_url,
        timeout=30,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    h1 = soup.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else ""
    if not title:
        title_tag = soup.find("title")
        title = title_tag.get_text(" ", strip=True) if title_tag else "Untitled"

    body = extract_article_text(soup)
    if not body:
        body = "No article text extracted."

    return title, body, mirror_url


def main() -> None:
    if not ARTICLES_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {ARTICLES_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    links = [
        line.strip()
        for line in ARTICLES_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    for link in links:
        try:
            title, body, mirror_url = scrape_article(link)
            path = unique_output_path(slugify(title))
            content = (
                f"Title: {title}\n"
                f"Original URL: {link}\n"
                f"Mirror URL: {mirror_url}\n\n"
                f"{body}\n"
            )
            path.write_text(content, encoding="utf-8")
            print(f"Saved: {path}")
        except Exception as e:
            print(f"Failed: {link} -> {e}")


if __name__ == "__main__":
    main()
