import os
import sys
import json
import subprocess
import urllib.request

# Configuration
BRAIN_BIN = "/home/shane/.openclaw/workspace/willie-brain/willie-brain-bin"
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")

def get_embedding(text):
    """Fetch embedding vector from OpenRouter (using affordable text-embedding-3-small)"""
    url = "https://openrouter.ai/api/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }
    data = {
        "model": "openai/text-embedding-3-small",
        "input": text
    }
    req = urllib.request.Request(url, data=json.dumps(data).encode(), headers=headers)
    with urllib.request.urlopen(req) as res:
        response = json.loads(res.read().decode())
        return response['data'][0]['embedding']

def remember(text, role):
    """Save text to the Rust brain"""
    vector = get_embedding(text)
    vector_json = json.dumps(vector)
    subprocess.run([BRAIN_BIN, "remember", text, role, vector_json], check=True)

def search(query_text, limit=5):
    """Search for relevant context in the Rust brain"""
    vector = get_embedding(query_text)
    vector_json = json.dumps(vector)
    result = subprocess.run([BRAIN_BIN, "search", vector_json, "--limit", str(limit)], 
                            capture_output=True, text=True, check=True)
    return result.stdout

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "remember":
        remember(sys.argv[2], sys.argv[3])
    elif mode == "search":
        print(search(sys.argv[2]))
