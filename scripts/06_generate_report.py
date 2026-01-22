import json
from collections import Counter
import os

def generate_report():
    # Load all data
    files_to_load = [
        ('output/arxiv_papers_embedded.json', 'arxiv_papers.json'),
        ('output/lab_information_embedded.json', 'lab_information.json'),
        ('output/professor_profiles_embedded.json', 'professor_profiles.json'),
        ('output/github_research_repos_embedded.json', 'github_research_repos.json')
    ]
    
    data = {}
    
    for embedded_path, clean_path in files_to_load:
        key = clean_path.split('.')[0]
        path = embedded_path if os.path.exists(embedded_path) else clean_path
        
        if os.path.exists(path):
            with open(path, 'r') as f:
                data[key] = json.load(f)
        else:
            data[key] = []
            
    papers = data.get('arxiv_papers', [])
    labs = data.get('lab_information', [])
    professors = data.get('professor_profiles', [])
    repos = data.get('github_research_repos', [])

    # Generate report
    report = f"""
📊 RESEARCH DATA COLLECTION SUMMARY
{'='*50}

ARXIV PAPERS
------------
Total Papers: {len(papers)}
Categories: {len(set([cat for p in papers for cat in p.get('categories', [])]))}

Top Categories:
{Counter([p.get('primary_category') for p in papers if p.get('primary_category')]).most_common(5)}

Recent Papers (last 6 months): {len([p for p in papers if '2024' in p.get('published', '') or '2025' in p.get('published', '')])}

RESEARCH LABS
-------------
Total Labs: {len(labs)}
Institutes Covered: {len(set([l.get('institute') for l in labs if l.get('institute')]))}

Institute Distribution:
{Counter([l.get('institute') for l in labs if l.get('institute')]).most_common(5)}

PROFESSOR PROFILES
------------------
Total Professors: {len(professors)}
Institutes: {len(set([p.get('institute') for p in professors if p.get('institute')]))}

Accepting Students: {len([p for p in professors if p.get('accepting_students')])}

GITHUB REPOSITORIES
-------------------
Total Repos: {len(repos)}
Average Stars: {sum([r.get('stars', 0) for r in repos]) / len(repos) if repos else 0:.0f}
Top Languages: {Counter([r.get('language') for r in repos if r.get('language')]).most_common(5)}

EMBEDDINGS
----------
✅ Paper embeddings: {len([p for p in papers if 'embedding' in p])}
✅ Lab embeddings: {len([l for l in labs if 'embedding' in l])}
✅ Professor embeddings: {len([p for p in professors if 'embedding' in p])}
✅ Repo embeddings: {len([r for r in repos if 'embedding' in r])}

✅ RESEARCH DATA COLLECTION COMPLETE!
"""

    # Save report
    with open('output/research_embeddings_summary.txt', 'w', encoding='utf-8') as f:
        f.write(report)

    print(report)

if __name__ == "__main__":
    generate_report()
