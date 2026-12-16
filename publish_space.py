"""Publish only the reviewed Docker demo inputs, never local models or credentials."""
import argparse
from pathlib import Path
import re
from huggingface_hub import HfApi, CommitOperationAdd

ROOT = Path(__file__).resolve().parent
CARD = """---
title: IntentBot
emoji: 💬
colorFrom: pink
colorTo: purple
sdk: docker
app_port: 7860
models:
  - canaus821/IntentBot
---
# IntentBot

[Source and evaluation](https://github.com/canaus-lumi/IntentBot) · [Model weights](https://huggingface.co/canaus821/IntentBot)

Start with **Chat → Quick prompts**. Local inference requires no credentials. External service cards
do not execute transactions. Use fictional data. Shopping list items are stored on the server.
Optional provider connections send your key through the app server and can incur charges.
"""


def deploy_files():
    paths = ["Dockerfile", ".dockerignore", "launch_intentbot.py",
             "application/requirements.txt", "application/model_sha256.json",
             "application/responses.json", "application/intent_registry.json"]
    paths += ["application/" + name + ".py" for name in (
        "app", "chat_ui", "client", "connections", "inference", "llm_client",
        "llm_settings", "main", "prompts", "routing", "service_dispatch")]
    for pattern in ("application/chat_assets/*.css", "application/chat_assets/*.svg",
                    "application/chat_assets/domains.json", "source_code/data/processed/label2id.json",
                    "source_code/data/processed/oos_test.csv",
                    "source_code/stage3_results/oos_thresholds.json",
                    "source_code/stage3_results/classification_metrics.json",
                    "source_code/stage3_results/oos_test_metrics.json",
                    "source_code/adaptive_routing/routing_thresholds.json",
                    "source_code/*/evaluation_results.json",
                    "source_code/llm_benchmark/runs/evaluation_results.json",
                    "source_code/figures/stage3/*.png", "source_code/*/figures/*.png",
                    "source_code/llm_benchmark/runs/figures/*.png"):
        paths.extend(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern))
    for name in sorted(set(paths)):
        path = ROOT / name
        if not path.is_file() or path.is_symlink() or ROOT not in path.resolve().parents:
            raise ValueError(name)
        yield name, path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="IntentBot")
    parser.add_argument("--update", action="store_true", help="Update an existing Space owned by you.")
    args = parser.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", args.name):
        parser.error("Invalid Space name")
    api = HfApi()
    repo = api.whoami()["name"] + "/" + args.name
    ops = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=CARD.encode())]
    ops.extend(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
               for name, path in deploy_files())
    if args.update and api.space_info(repo).sdk != "docker":
        parser.error("The target is not a Docker Space. Use another name to preserve the static demo.")
    if not args.update:
        api.create_repo(repo_id=repo, repo_type="space", space_sdk="docker", private=False)
    api.create_commit(repo_id=repo, repo_type="space", operations=ops,
                      commit_message="Deploy IntentBot classifiers and Streamlit workspace")
    print("https://huggingface.co/spaces/" + repo)
