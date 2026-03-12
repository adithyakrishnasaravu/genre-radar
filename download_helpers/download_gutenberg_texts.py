"""Downloads plain-text books from Project Gutenberg by ID and saves them to labelled directories.

Reads Gutenberg IDs from two text files (romance and non-romance), fetches each
book from several candidate URL patterns, strips the standard boilerplate header
and footer, and writes the cleaned text to data/romance/ or data/non_romance/.

Usage:
    python download_gutenberg_texts.py

Expected input files (one ID per line) in the same directory:
    romance_ids.txt
    non_romance_ids.txt

Output directories (created if missing):
    data/romance/
    data/non_romance/
"""



import os
import time
import requests
from typing import List, Optional

ROMANCE_IDS_PATH = "romance_ids.txt"
NON_ROMANCE_IDS_PATH = "non_romance_ids.txt"

OUT_DIR_ROMANCE = os.path.join("data", "romance")
OUT_DIR_NON_ROMANCE = os.path.join("data", "non_romance")

REQUEST_TIMEOUT = 20           # seconds per request
SLEEP_BETWEEN_DOWNLOADS = 0.7  # seconds between requests
USER_AGENT = "gutenberg-downloader (contact: your_email@example.com)"
MIN_TEXT_SIZE = 5000           # minimum character count for a valid book


def read_ids(path: str) -> List[int]:
    """Read a file containing one integer ID per line."""
    ids = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ids.append(int(line))
            except ValueError:
                # ignore bad lines like headers/empty lines
                pass
    return ids


def candidate_urls(gid: int) -> List[str]:
    """
    Return a list of common plain-text URL patterns for a Gutenberg ID.
    We'll try each in order until one succeeds.
    """
    return [
        f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt",      # UTF-8 modern
        f"https://www.gutenberg.org/files/{gid}/{gid}.txt",        # legacy
        f"https://www.gutenberg.org/ebooks/{gid}.txt.utf-8",       # alternate
        f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt", # cached txt
        f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}-0.txt",
    ]


def fetch_text(url: str) -> Optional[str]:
    """Try to download plain text from a single URL.

    Args:
        url: URL to fetch.

    Returns:
        Response text on success, or None on failure.
    """
    try:
        r = requests.get(url, timeout=REQUEST_TIMEOUT, headers={"User-Agent": USER_AGENT})
        if r.status_code == 200:
            encoding = r.encoding or "utf-8"
            r.encoding = encoding
            return r.text
    except requests.RequestException:
        pass
    return None


def strip_gutenberg_boilerplate(text: str) -> str:
    """Remove the standard Project Gutenberg header and footer if present.

    Tries several common marker variants. Returns the original text unchanged
    if no markers are found.

    Args:
        text: Full text of a downloaded Gutenberg file.

    Returns:
        Text with boilerplate removed, or the original if markers are absent.
    """
    start_idx = text.find("*** START OF THIS PROJECT GUTENBERG EBOOK")
    if start_idx == -1:
        start_idx = text.find("***START OF THE PROJECT GUTENBERG EBOOK")
    if start_idx == -1:
        start_idx = text.find("*** START")

    end_idx = text.find("*** END OF THIS PROJECT GUTENBERG EBOOK")
    if end_idx == -1:
        end_idx = text.find("***END OF THE PROJECT GUTENBERG EBOOK")
    if end_idx == -1:
        end_idx = text.rfind("*** END")

    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        return text[start_idx:end_idx]
    return text


def download_one_book(gid: int, out_dir: str) -> Optional[str]:
    """
    Download a single book by Gutenberg ID and save it to out_dir.
    Returns the output path on success, or None on failure.
    """
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{gid}.txt")

    # Skip if already downloaded
    if os.path.exists(out_path):
        print(f"[skip] {gid} already exists.")
        return out_path

    for url in candidate_urls(gid):
        text = fetch_text(url)
        if text and len(text) >= MIN_TEXT_SIZE:
            cleaned = strip_gutenberg_boilerplate(text)
            if len(cleaned) < MIN_TEXT_SIZE:
                cleaned = text

            with open(out_path, "w", encoding="utf-8", errors="ignore") as f:
                f.write(cleaned)
            print(f"[ok]   {gid} -> {out_path}")
            time.sleep(SLEEP_BETWEEN_DOWNLOADS)
            return out_path

    print(f"[fail] {gid} (no valid URL/text found)")
    return None


def download_many(ids: List[int], out_dir: str) -> None:
    """Download a list of books into out_dir, skipping already-downloaded files.

    Args:
        ids: List of Gutenberg integer IDs.
        out_dir: Output directory path.
    """
    ok = 0
    for i, gid in enumerate(ids, 1):
        download_one_book(gid, out_dir)
        if os.path.exists(os.path.join(out_dir, f"{gid}.txt")):
            ok += 1
        if i % 50 == 0:
            print(f"... progress: {i} / {len(ids)} (ok so far: {ok})")
    print(f"Done: {ok} / {len(ids)} saved to {out_dir}")


if __name__ == "__main__":
    romance_ids = read_ids(ROMANCE_IDS_PATH)
    non_romance_ids = read_ids(NON_ROMANCE_IDS_PATH)

    print(f"Romance IDs: {len(romance_ids)}")
    print(f"Non-romance IDs: {len(non_romance_ids)}")

    print("\nDownloading romance texts...")
    download_many(romance_ids, OUT_DIR_ROMANCE)

    print("\nDownloading non-romance texts...")
    download_many(non_romance_ids, OUT_DIR_NON_ROMANCE)

    print("\nAll downloads attempted.")
