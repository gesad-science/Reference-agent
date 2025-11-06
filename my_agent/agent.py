from google.adk.agents.llm_agent import Agent

from typing import List
import re

import bibtexparser
import re
import json

import requests
from bs4 import BeautifulSoup

from google.adk.a2a.utils.agent_to_a2a import to_a2a
import uvicorn


def search_academic_api(query: str) -> str:
    results = {
        "query": query,
        "found_in": None,
        "papers": [],
        "status": "not_found"
    }

    headers = {"User-Agent": "ReferenceChecker/1.0"}

    # --- Try Semantic Scholar API ---
    try:
        sem_url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={query}&limit=3&fields=title,authors,url,year,venue,abstract"
        sem_response = requests.get(sem_url, headers=headers, timeout=10)
        if sem_response.status_code == 200:
            data = sem_response.json()
            if data.get("data"):
                results["found_in"] = "Semantic Scholar"
                results["papers"] = data["data"]
                results["status"] = "ok"
                return json.dumps(results, indent=2)
    except Exception as e:
        results["status"] = f"error_semantic_scholar: {e}"

    # --- Try arXiv API ---
    try:
        arxiv_url = f"http://export.arxiv.org/api/query?search_query=all:{query}&start=0&max_results=3"
        arxiv_response = requests.get(arxiv_url, headers=headers, timeout=10)
        if arxiv_response.status_code == 200 and "<entry>" in arxiv_response.text:
            entries = arxiv_response.text.split("<entry>")
            papers = []
            for entry in entries[1:]:
                title_start = entry.find("<title>") + 7
                title_end = entry.find("</title>")
                title = entry[title_start:title_end].strip()

                link_start = entry.find("<id>") + 4
                link_end = entry.find("</id>")
                link = entry[link_start:link_end].strip()

                papers.append({"title": title, "url": link})
            results["found_in"] = "arXiv"
            results["papers"] = papers
            results["status"] = "ok"
            return json.dumps(results, indent=2)
    except Exception as e:
        results["status"] = f"error_arxiv: {e}"

    

def search_reference_online(query: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0"}
    search_url = f"https://www.google.com/search?q={query}+filetype:pdf"
    response = requests.get(search_url, headers=headers)

    results = {
        "query": query,
        "links_found": [],
        "pdf_links": [],
        "status": "ok"
    }

    if response.status_code != 200:
        results["status"] = f"error: HTTP {response.status_code}"
        return json.dumps(results, indent=2)

    soup = BeautifulSoup(response.text, "html.parser")
    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"]
        if "http" in href and not href.startswith("/"):
            results["links_found"].append(href)
            if href.lower().endswith(".pdf") or "pdf" in href.lower():
                results["pdf_links"].append(href)

    if not results["links_found"]:
        results["status"] = "no_results"

    return json.dumps(results, indent=2)

def validate_reference_format(reference_text: str) -> str:
    result = {
        "detected_format": None,
        "is_valid": False,
        "errors": [],
        "fields": {}
    }

    try:
        bib_data = bibtexparser.loads(reference_text)
        if bib_data.entries:
            result["detected_format"] = "BibTeX"
            result["is_valid"] = True
            result["fields"] = bib_data.entries[0]
            return json.dumps(result, indent=2)
    except Exception as e:
        result["errors"].append(str(e))

    apa_pattern = r"\([A-Z][a-z]+, \d{4}\)"
    mla_pattern = r"[A-Z][a-z]+, [A-Z][a-z]+\. .+\d{4}\."
    
    if re.search(apa_pattern, reference_text):
        result["detected_format"] = "APA-like"
        result["is_valid"] = True
    elif re.search(mla_pattern, reference_text):
        result["detected_format"] = "MLA-like"
        result["is_valid"] = True
    else:
        result["detected_format"] = "Unrecognized or plain text"

    return json.dumps(result, indent=2)

def extract_links(input_text: str) -> List[str]:
    return re.findall(r'https?://\S+', input_text)


REFERENCE_AGENT_ROLE = """
You are a Reference Verification Agent.
Your task is to receive a citation, text, or BibTeX entry and:

1. Check whether there is a link in the input.
2. If a link is found, access it and verify if the content matches the citation.
3. If no link is found, search for the citation or reference information on the web.
4. Evaluate whether the citation matches the source.
5. Return a JSON report in the following structure:
   {
     "status": "valid" | "invalid" | "not_found" | "error",
     "reason": "explanation of why this status was chosen",
     "source_link": "link used (if any)",
     "matched_excerpt": "portion of the source text that confirms or contradicts the citation"
   }
"""


root_agent = Agent(
    model='gemini-2.5-flash',
    name='root_agent',
    instruction=REFERENCE_AGENT_ROLE,
    tools=[extract_links, search_academic_api, validate_reference_format],
)

#adk run my_agent

if __name__ == "__main__":
    app = to_a2a(root_agent)
    uvicorn.run(app, host="0.0.0.0", port=8081)

