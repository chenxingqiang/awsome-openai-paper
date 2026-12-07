import csv
import requests

# Path to the CSV file containing the paper data
csv_path = "/Users/xingqiangchen/PyProjects/search_papers/openai/data/openai_all_papers.csv"


def paper_urls(cell):
    """Split a paper_link cell into downloadable URLs.

    A cell may hold more than one link, separated by ';'.
    arXiv abstract URLs are rewritten to the PDF URL.
    """
    if not cell or not str(cell).strip():
        return []
    urls = []
    for part in str(cell).split(";"):
        link = part.strip()
        if not link:
            continue
        if "/abs/" in link and "arxiv.org" in link:
            link = link.replace("/abs/", "/pdf/", 1)
            if not link.endswith(".pdf"):
                link += ".pdf"
        urls.append(link)
    return urls


# Loop through each row in the CSV file
with open(csv_path) as csvfile:
    reader = csv.DictReader(csvfile)
    for row in reader:
        links = paper_urls(row.get("paper_link"))
        if not links:
            continue
        date_published = row["date_published"].replace(",", "-").replace(" ", "")
        blog_name = row["blog_name"]
        for index, link in enumerate(links, start=1):
            suffix = "" if len(links) == 1 else f"-{index}"
            filename = f"./data/papers/{date_published}_{blog_name}{suffix}.pdf"
            try:
                response = requests.get(link, timeout=60)
                response.raise_for_status()
                with open(filename, "wb") as outfile:
                    outfile.write(response.content)
            except Exception:
                print(f"Failed to download paper {link}")