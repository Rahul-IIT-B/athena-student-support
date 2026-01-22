from sentence_transformers import SentenceTransformer
import json
import os

def generate_embeddings():
    # Load model
    print("Loading model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    print("Generating research embeddings...")

    files = [
        ('output/arxiv_papers.json', 'output/arxiv_papers_embedded.json', 'paper'),
        ('output/lab_information.json', 'output/lab_information_embedded.json', 'lab'),
        ('output/professor_profiles.json', 'output/professor_profiles_embedded.json', 'prof'),
        ('output/github_research_repos.json', 'output/github_research_repos_embedded.json', 'repo')
    ]

    for input_file, output_file, type_key in files:
        if not os.path.exists(input_file):
            print(f"⚠️ Input file not found: {input_file}. Skipping.")
            continue

        with open(input_file, 'r') as f:
            data = json.load(f)
        
        print(f"Generating embeddings for {len(data)} {type_key}s...")
        
        texts = []
        if type_key == 'paper':
            texts = [f"{p.get('title','')} {p.get('abstract','')[:300]} {' '.join(p.get('categories',[]))}" for p in data]
        elif type_key == 'lab':
            texts = [f"{l.get('name','')} {l.get('description','')} {' '.join(l.get('research_areas',[]))}" for l in data]
        elif type_key == 'prof':
            texts = [f"{p.get('name','')} {p.get('research_interests','')} {' '.join(p.get('recent_papers',[]))}" for p in data]
        elif type_key == 'repo':
            texts = [f"{r.get('name','')} {r.get('description','')} {' '.join(r.get('topics',[]))}" for r in data]
        
        if texts:
            embeddings = model.encode(texts, show_progress_bar=True)
            for i, item in enumerate(data):
                item['embedding'] = embeddings[i].tolist()
        
        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2)
            
    print("✅ All research embeddings generated!")

if __name__ == "__main__":
    generate_embeddings()
