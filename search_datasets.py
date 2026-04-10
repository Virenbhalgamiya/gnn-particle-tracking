import requests, json

headers = {"Authorization": "Bearer KGAT_4cb5b58a48223c6eba04418891131779"}

def search(term):
    r = requests.get(
        "https://www.kaggle.com/api/v1/datasets/list",
        params={"search": term},
        headers=headers
    )
    data = r.json()
    if isinstance(data, list):
        return data
    print("Unexpected:", str(data)[:200])
    return []

for term in ["particle tracking hits", "CERN LHC", "electron photon CMS", "high energy physics jets", "MAGIC telescope gamma"]:
    print(f"\n=== {term} ===")
    results = search(term)
    for d in results[:5]:
        mb = d.get("totalBytes", 0) // 1024 // 1024
        print(f"  {d.get('ref','?')} | {mb}MB | {d.get('titleNullable', d.get('title',''))}")
