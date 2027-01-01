import os, sys
from huggingface_hub import HfApi

SPACE = "jacksparrow1925/astronaut-health-monitor"    # <-- change YOUR_HF_USERNAME once

here = os.path.dirname(os.path.abspath(__file__))
token_file = os.path.join(here, "hf_token.txt")
token = os.environ.get("HF_TOKEN", "")
if not token and os.path.exists(token_file):
    token = open(token_file, encoding="utf-8-sig").read().strip()
if not token:
    sys.exit("No token found. Paste it into hf_token.txt and save.")
if SPACE.startswith("YOUR_HF_USERNAME"):
    sys.exit("Edit SPACE at the top of upload_hf.py to your-username/space-name")

api = HfApi(token=token)
api.create_repo(repo_id=SPACE, repo_type="space", space_sdk="docker", exist_ok=True)
api.upload_folder(folder_path=os.path.join(here, "deploy"), repo_id=SPACE, repo_type="space",
                  commit_message="deploy", ignore_patterns=["__pycache__/*"])

owner, name = SPACE.split("/")
print("Uploaded. Watch the build here: https://huggingface.co/spaces/" + SPACE)
print("Public link once it says Running: https://" + (owner + "-" + name).lower().replace("_", "-") + ".hf.space")