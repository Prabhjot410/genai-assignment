import re
import json
import time
import argparse
import collections
import os
import requests
import fitz
from tqdm import tqdm

TARGET_CATEGORIES = {"cs.AI", "cs.LG"}
MIN_DOCS          = 500
REQUEST_DELAY     = 3        # seconds between PDF downloads (be polite)
TIMEOUT           = 30
ARXIV_PDF_URL     = "https://arxiv.org/pdf/{id}"


_HTML_TAG     = re.compile(r"<[^>]+>")
_XML_ENTITY   = re.compile(r"&[a-zA-Z]+;|&#\d+;")
_LATEX_INNER  = re.compile(r"\\[a-zA-Z]+\{([^}]*)\}")   # keep inner text
_LATEX_MATH   = re.compile(r"\$[^$]*\$|\\\(.*?\\\)")
_CITATION     = re.compile(r"\[\d+(?:,\s*\d+)*\]")
_URL          = re.compile(r"https?://\S+")
_EMAIL        = re.compile(r"\S+@\S+\.\S+")
_PAGE_NUM     = re.compile(r"^\s*\d+\s*$", re.MULTILINE)
_ARXIV_STAMP  = re.compile(
    r"arXiv:\S+\s+\[.*?\]\s+\d+\s+\w+\s+\d{4}", re.IGNORECASE
)
# Cut everything from References / Bibliography onwards
_REF_SECTION  = re.compile(
    r"\n\s*(References|Bibliography|Acknowledgements?|Appendix)\s*\n.*",
    re.IGNORECASE | re.DOTALL,
)
_MULTI_SPACE  = re.compile(r"[ \t]{2,}")
_MULTI_NL     = re.compile(r"\n{3,}")


def clean_text(raw: str) -> str:
    """
    Remove noise from abstract or full-text:
      HTML/XML tags, LaTeX commands, math, citation markers,
      URLs, emails, arXiv stamps, lone page numbers, references section.
    """
    text = raw

    # Cut references section (mainly needed for full text)
    text = _REF_SECTION.sub("", text)

    # arXiv header stamps
    text = _ARXIV_STAMP.sub(" ", text)

    # HTML / XML
    text = _HTML_TAG.sub(" ", text)
    text = _XML_ENTITY.sub(" ", text)

    # LaTeX — keep the inner readable text
    text = _LATEX_INNER.sub(r"\1", text)
    text = _LATEX_MATH.sub(" ", text)
    # Remaining bare backslash commands
    text = re.sub(r"\\[a-zA-Z]+", " ", text)
    text = re.sub(r"[{}]", " ", text)

    # Citations, URLs, emails
    text = _CITATION.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)

    # Lone page numbers (full-text artefact)
    text = _PAGE_NUM.sub("", text)

    # Whitespace normalisation
    text = _MULTI_SPACE.sub(" ", text)
    text = _MULTI_NL.sub("\n\n", text)

    return text.strip()


def tokenise(text: str) -> list:
    tokens = []
    for tok in text.split():
        tok = tok.strip(".,;:!?\"'()[]{}")
        if tok:
            tokens.append(tok.lower())
    return tokens


def matches_category(categories_str: str) -> bool:
    return bool(set(categories_str.strip().split()) & TARGET_CATEGORIES)


def load_from_metadata(filepath: str, limit: int = None) -> list:
    """
    Stream the Kaggle arXiv JSONL snapshot and collect matching papers.
    Each paper dict has:
        id, title, abstract, categories, authors,
        clean_abstract  <-- primary text field for RAG pipeline
        fulltext        <-- empty here; filled by enrich_with_fulltext()
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"\n[ERROR] File not found: {filepath}\n"
        )

    docs = []
    print(f"\n[Step 1] Loading metadata from:\n  {filepath}")
    print(f"[Step 1] Filtering categories : {TARGET_CATEGORIES}\n")

    with open(filepath, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            if not matches_category(rec.get("categories", "")):
                continue

            abstract = rec.get("abstract", "").strip()
            title    = rec.get("title", "").strip().replace("\n", " ")

            # Skip papers with very short abstracts
            if len(abstract.split()) < 20:
                continue

            # Combined text: title + abstract  (document text for RAG)
            raw_combined = f"{title}. {abstract}"
            cleaned      = clean_text(raw_combined)

            docs.append({
                "id"            : rec.get("id", f"doc_{len(docs)}"),
                "title"         : clean_text(title),
                "abstract"      : clean_text(abstract),   # raw cleaned abstract
                "categories"    : rec.get("categories", ""),
                "authors"       : rec.get("authors", ""),
                "clean_abstract": cleaned,                 # primary RAG text
                "fulltext"      : "",                      # pdf fulltext
            })

            if limit and len(docs) >= limit:
                print(f"[Step 1] Reached --limit of {limit} documents.")
                break

            # Progress every 50k lines
            if line_no % 50_000 == 0:
                print(f"  ... scanned {line_no:,} lines | collected {len(docs):,} docs")

    print(f"\n[Step 1] Total collected: {len(docs):,} documents")
    return docs


def download_pdf(paper_id: str, retries: int = 3):
    """Download PDF bytes from arxiv.org. Returns None on failure."""
    url = ARXIV_PDF_URL.format(id=paper_id)
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=TIMEOUT, headers={
                "User-Agent": "arxiv-rag-pipeline/1.0 (academic assignment)"
            })
            if resp.status_code == 200:
                return resp.content
            elif resp.status_code == 429:
                wait = 60 * attempt
                print(f"  [RATE LIMIT] waiting {wait}s ...")
                time.sleep(wait)
            else:
                print(f"  [HTTP {resp.status_code}] {paper_id}")
                return None
        except requests.RequestException as exc:
            print(f"  [REQUEST ERROR {attempt}/{retries}] {exc}")
            time.sleep(5 * attempt)
    return None


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract raw text from PDF bytes using PyMuPDF."""
    try:
        doc   = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages = [page.get_text("text") for page in doc]
        doc.close()
        return "\n".join(pages)
    except Exception as exc:
        print(f"  [PDF EXTRACT ERROR] {exc}")
        return ""


def enrich_with_fulltext(docs: list, delay: float = REQUEST_DELAY) -> list:
    """
    For each doc, download its PDF, extract + clean full text,
    store in doc['fulltext'].  Skips gracefully on failure.
    """

    iterator = tqdm(docs, desc="Fetching PDFs", unit=" papers")
    failed   = []

    for i, doc in enumerate(iterator, 1):
        pid       = doc["id"]
        pdf_bytes = download_pdf(pid)
        if not pdf_bytes:
            failed.append(pid)
            continue

        raw = extract_pdf_text(pdf_bytes)
        if not raw.strip():
            failed.append(pid)
            continue

        doc["fulltext"] = clean_text(raw)

        if i < len(docs):
            time.sleep(delay)

    if failed:
        print(f"\n[Step 1] Failed to fetch {len(failed)} PDFs: {failed[:5]} ...")
    return docs


def compute_stats(docs: list, text_key: str = "clean_abstract") -> dict:
    """
    Compute stats required by the assignment:
      total_documents  |  avg_document_length  |  vocabulary_size
    """
    vocab        = collections.Counter()
    token_counts = []
    cat_counter  = collections.Counter()

    for doc in docs:
        text   = doc.get(text_key) or doc.get("clean_abstract", "")
        tokens = tokenise(text)
        token_counts.append(len(tokens))
        vocab.update(tokens)
        for cat in doc["categories"].split():
            cat_counter[cat] += 1

    total = len(docs)
    return {
        "total_documents"    : total,
        "avg_document_length": round(sum(token_counts) / total, 2) if total else 0,
        "min_document_length": min(token_counts) if token_counts else 0,
        "max_document_length": max(token_counts) if token_counts else 0,
        "total_tokens"       : sum(token_counts),
        "vocabulary_size"    : len(vocab),
        "top_20_tokens"      : vocab.most_common(20),
        "top_categories"     : cat_counter.most_common(10),
        "text_field_used"    : text_key,
    }


def print_report(stats: dict) -> None:
    sep = "-" * 52
    print(f"\n{'='*52}")
    print(f"  STEP 1 REPORT  [{stats['text_field_used']}]")
    print(f"{'='*52}")
    print(f"  Total documents          : {stats['total_documents']:>10,}")
    print(f"  Total tokens             : {stats['total_tokens']:>10,}")
    print(sep)
    print(f"  Avg document length      : {stats['avg_document_length']:>10.1f} tokens")
    print(f"  Min document length      : {stats['min_document_length']:>10,} tokens")
    print(f"  Max document length      : {stats['max_document_length']:>10,} tokens")
    print(sep)
    print(f"  Vocabulary size          : {stats['vocabulary_size']:>10,} unique tokens")
    print(f"{'='*52}")

    print("\n  Top 10 categories:")
    print(f"  {'Category':<20} {'Count':>6}")
    print(f"  {'-'*20} {'-'*6}")
    for cat, cnt in stats["top_categories"]:
        print(f"  {cat:<20} {cnt:>6,}")

    print("\n  Top 20 most frequent tokens:")
    print(f"  {'Rank':<5} {'Token':<22} {'Count':>8}")
    print(f"  {'-'*5} {'-'*22} {'-'*8}")
    for rank, (tok, cnt) in enumerate(stats["top_20_tokens"], 1):
        print(f"  {rank:<5} {tok:<22} {cnt:>8,}")
    print()


def save_docs(docs: list, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(docs, fh, indent=2, ensure_ascii=False)
    print(f"[Step 1] Saved {len(docs):,} docs    -> {path}")


def save_stats(stats: dict, path: str = "step1_stats.json") -> None:
    s = dict(stats)
    s["top_20_tokens"]  = [{"token": t, "count": c} for t, c in stats["top_20_tokens"]]
    s["top_categories"] = [{"category": c, "count": n} for c, n in stats["top_categories"]]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(s, fh, indent=2)
    print(f"[Step 1] Saved stats          -> {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Step 1 - Load & clean arXiv dataset for Agentic RAG assignment"
    )
    parser.add_argument(
        "--input", "-i",
        default=r"dataset\arxiv-metadata-oai-snapshot.json",
        help="Path to arxiv-metadata-oai-snapshot.json"
    )
    parser.add_argument(
        "--limit", "-n",
        type=int, default=500,
        help="Max matching documents to load (default: 500)"
    )
    parser.add_argument(
        "--output", "-o",
        default="docs.json",
        help="Output cleaned docs file (default: docs.json)"
    )
    parser.add_argument(
        "--fulltext",
        action="store_true",
        help="Also download PDFs and extract full text (slow; needs requests + pymupdf)"
    )
    parser.add_argument(
        "--delay",
        type=float, default=REQUEST_DELAY,
        help=f"Seconds between PDF downloads (default: {REQUEST_DELAY})"
    )
    args = parser.parse_args()

    # 1. Load abstracts from metadata JSON
    docs = load_from_metadata(filepath=args.input, limit=args.limit)

    if len(docs) < MIN_DOCS:
        print(f"\n[WARNING] Only {len(docs)} docs - assignment requires {MIN_DOCS} minimum.")
        print("          Increase --limit or check dataset file.")
    else:
        print(f"[OK] {len(docs):,} documents loaded (>= {MIN_DOCS} required)\n")

    # 2. Stats on abstracts (always computed)
    abstract_stats = compute_stats(docs, text_key="clean_abstract")
    print_report(abstract_stats)

    # 3. Optional: enrich with full PDF text
    if args.fulltext:
        print("\n[Step 1] --fulltext mode: fetching PDFs from arxiv.org ...")
        docs = enrich_with_fulltext(docs, delay=args.delay)

        fulltext_docs = [d for d in docs if d.get("fulltext")]
        if fulltext_docs:
            ft_stats = compute_stats(fulltext_docs, text_key="fulltext")
            print("\n[Full-text stats]")
            print_report(ft_stats)
            save_stats(ft_stats, "step1_stats_fulltext.json")

    # 4. Save docs + stats
    save_docs(docs, args.output)
    save_stats(abstract_stats, "step1_stats.json")

    # 5. Quick preview
    print("\n[Step 1] Sample document (first entry):")
    sample = docs[0]
    print(f"  ID         : {sample['id']}")
    print(f"  Title      : {sample['title'][:80]}")
    print(f"  Categories : {sample['categories']}")
    print(f"  Abstract   : {sample['clean_abstract'][:200]} ...")
    if sample.get("fulltext"):
        print(f"  Full text  : {sample['fulltext'][:200]} ...")

    print("\n[DONE] Step 1 complete.")
    print("       Next -> python step2_chunk.py --input docs.json")


if __name__ == "__main__":
    main()