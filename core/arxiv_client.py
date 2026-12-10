import requests
import xml.etree.ElementTree as ET
import logging
import re

logger = logging.getLogger(__name__)

ARXIV_API_URL = "http://export.arxiv.org/api/query"

def search_arxiv(query: str, max_results: int = 5):
    """
    Search ArXiv for papers matching the query.
    Returns a list of dicts with title, summary, link, and authors.
    """
    params = {
        "search_query": f"all:{query}",
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending"
    }
    try:
        response = requests.get(ARXIV_API_URL, params=params, timeout=10)
        response.raise_for_status()
        
        root = ET.fromstring(response.content)
        entries = []
        
        # XML Namespace for Atom
        ns = {'atom': 'http://www.w3.org/2005/Atom'}
        
        for entry in root.findall('atom:entry', ns):
            arxiv_id = entry.find('atom:id', ns).text.split('/')[-1]
            title = entry.find('atom:title', ns).text.strip().replace('\n', ' ')
            summary = entry.find('atom:summary', ns).text.strip().replace('\n', ' ')
            # Direct PDF link is more useful for our portal
            link = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            
            authors = []
            for author in entry.findall('atom:author', ns):
                name = author.find('atom:name', ns).text
                authors.append(name)
            
            entries.append({
                "id": arxiv_id,
                "title": title,
                "summary": summary,
                "link": link,
                "authors": ", ".join(authors),
                "published": entry.find('atom:published', ns).text[:10]
            })
            
        return entries
    except Exception as e:
        logger.error(f"ArXiv search error: {e}")
        return []

def get_latest_papers(categories: list[str], limit_per_cat: int = 2):
    """
    Fetch latest papers for a list of categories.
    """
    all_papers = []
    seen_links = set()
    
    for cat in categories:
        query = cat
        papers = search_arxiv(query, max_results=limit_per_cat)
        for p in papers:
            if p['link'] not in seen_links:
                all_papers.append(p)
                seen_links.add(p['link'])
                
    return all_papers

def download_arxiv_pdf(url: str, save_path: str):
    """Download PDF from ArXiv with proper User-Agent to avoid blocks."""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    try:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        with open(save_path, 'wb') as f:
            f.write(response.content)
        return True
    except Exception as e:
        logger.error(f"Failed to download ArXiv PDF: {e}")
        return False
