import json
from urllib.request import Request, urlopen

with urlopen("http://localhost:8000/health") as response:
    assert json.load(response)["status"] == "ok"
request = Request(
    "http://localhost:8000/predict",
    data=json.dumps({"images": [[[0] * 8 for _ in range(8)]]}).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request) as response:
    result = json.load(response)
    assert 0 <= result["classes"][0] <= 9
    print(result)
