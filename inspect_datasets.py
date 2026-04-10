import requests, json

headers = {"Authorization": "Bearer KGAT_4cb5b58a48223c6eba04418891131779"}

# Try correct endpoint
for ref in [
    "lavanyashukla01/dark-matter-from-opera-experiments",
    "krutarthkayparmar/electron-photon-cms-ml4sci",
    "younusmohamed/particle-physics-event-classification-dataset",
]:
    owner, name = ref.split("/")
    # Try files endpoint directly
    r = requests.get(
        f"https://www.kaggle.com/api/v1/datasets/{owner}/{name}/files",
        headers=headers
    )
    print(f"\n{ref} => {r.status_code}")
    if r.status_code == 200:
        data = r.json()
        print(json.dumps(data, indent=2)[:800])
    else:
        print(r.text[:200])
