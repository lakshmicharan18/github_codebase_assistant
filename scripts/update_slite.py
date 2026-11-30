import os
import subprocess
import requests
import yaml
from openai import OpenAI

SLITE_API = "https://api.slite.com/v1"
SLITE_HEADERS = {"x-slite-api-key": os.environ["SLITE_API_KEY"]}
MODEL = "openai/gpt-oss-120b"
DRY_RUN = os.environ.get("DRY_RUN", "1") == "1"

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)


def sh(cmd):
    return subprocess.check_output(cmd, text=True)


before = os.environ.get("BEFORE_SHA", "")
if not before or set(before) == {"0"}:   # new branch / first push
    before = "HEAD~1"
after = os.environ.get("AFTER_SHA", "HEAD")

changed = sh(["git", "diff", "--name-only", before, after]).split()
print("Changed files:", changed)

doc_map = yaml.safe_load(open("docs-map.yml"))

for note_id, sources in doc_map.items():
    if str(note_id).startswith("<"):      # skip placeholder entries
        continue

    touched = [f for f in changed if any(f == s or f.startswith(s) for s in sources)]
    if not touched:
        continue

    diff = sh(["git", "diff", before, after, "--"] + touched)

    note = requests.get(
        f"{SLITE_API}/notes/{note_id}",
        headers=SLITE_HEADERS,
        params={"format": "md"},
    )
    note.raise_for_status()
    current = note.json()["content"]

    prompt = f"""Update this documentation note so it matches the code changes in the diff.
Rules:
- Change only what the diff makes inaccurate or incomplete.
- Keep the existing structure, headings, tone and the [Source: ...] citation style.
- Do not invent features that are not in the diff.
- Return ONLY the full updated markdown, with no commentary.

CURRENT NOTE:
{current}

DIFF:
{diff[:30000]}"""

    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    updated = resp.choices[0].message.content.strip()

    # remove accidental ```markdown fences
    if updated.startswith("```"):
        updated = updated.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    if DRY_RUN:
        print(f"--- DRY RUN: proposed update for {note_id} ---")
        print(updated)
        continue

    r = requests.put(
        f"{SLITE_API}/notes/{note_id}",
        headers=SLITE_HEADERS,
        json={"markdown": updated},
    )
    r.raise_for_status()
    print(f"Updated Slite note {note_id} because of: {touched}")