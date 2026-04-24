import json

with open("data/processed/meta/info.json", "r") as f:
    info = json.load(f)

print("Current:", info.get("codebase_version"))
info["codebase_version"] = "v3.0"

with open("data/processed/meta/info.json", "w") as f:
    json.dump(info, f, indent=2)

print("Done — updated to v3.0")