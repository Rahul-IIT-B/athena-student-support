import requests
import json
import time
import os

def collect_github_research_repos(github_token=None):
    """
    Collect research repositories from GitHub
    
    Get token from: https://github.com/settings/tokens
    """
    repos = []
    
    headers = {
        'Accept': 'application/vnd.github.v3+json'
    }
    if github_token:
        headers['Authorization'] = f'token {github_token}'
    
    # Search queries for research repos
    search_queries = [
        'machine learning research',
        'deep learning papers',
        'computer vision research',
        'NLP research',
        'reinforcement learning',
        'PyTorch research',
        'TensorFlow research',
        'medical AI',
        'climate AI'
    ]
    
    for query in search_queries:
        print(f"Searching GitHub for: {query}...")
        
        try:
            # GitHub Search API
            # If no token, we are limited to 10 requests per minute or less. 
            # We are making 9 queries, so might hit limit if not careful.
            url = f"https://api.github.com/search/repositories?q={query}+language:python+stars:>50&sort=stars&per_page=100"
            response = requests.get(url, headers=headers, timeout=10)
            
            if response.status_code != 200:
                print(f"  ⚠️ API error: {response.status_code}")
                if response.status_code == 403:
                    print("  Rate limit hit. Waiting 60s...")
                    time.sleep(60)
                continue
            
            data = response.json()
            
            for item in data.get('items', []):
                repos.append({
                    'id': f"repo_{item['id']}",
                    'name': item['name'],
                    'full_name': item['full_name'],
                    'description': item['description'],
                    'url': item['html_url'],
                    'stars': item['stargazers_count'],
                    'language': item['language'],
                    'topics': item.get('topics', []),
                    'created_at': item['created_at'],
                    'updated_at': item['updated_at'],
                    'search_query': query
                })
            
            print(f"  ✅ Found {len(data.get('items', []))} repos")
            time.sleep(5)  # Rate limiting
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            continue
    
    # Remove duplicates
    unique_repos = {r['id']: r for r in repos}.values()
    repos = list(unique_repos)
    
    return repos

if __name__ == "__main__":
    os.makedirs('output', exist_ok=True)
    # Collect repos
    # Note: Replace None with your token if available, e.g., "ghp_..."
    repos = collect_github_research_repos(github_token=None)

    # Save
    with open('output/github_research_repos.json', 'w') as f:
        json.dump(repos, f, indent=2)

    print(f"✅ Total research repos collected: {len(repos)}")
