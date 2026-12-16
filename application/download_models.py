"""Download only trusted published IntentBot model bundles; never overwrite local models."""
import argparse
from pathlib import Path
import shutil
import tempfile

# https://huggingface.co/canaus821/IntentBot
REQUIRED = {
    'baseline': ('classifier.joblib', 'tfidf.joblib', 'label2id.json', 'id2label.json'),
    'distilbert': ('model.safetensors', 'config.json', 'tokenizer.json',
                   'tokenizer_config.json', 'label2id.json', 'id2label.json'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-id', default='canaus821/IntentBot', help='Actual trusted Hugging Face model repository OWNER/REPO')
    parser.add_argument('--revision', default='476a07cb076398331b1dbdfa1706cc2560f5b325', help='Published model commit SHA')
    args = parser.parse_args()
    if args.repo_id == 'OWNER/REPO' or args.revision == 'COMMIT_SHA':
        parser.error('Model has not been configured. Supply the real repository and revision.')
    root = Path(__file__).resolve().parents[1] / 'local_models'
    if any((root / name).exists() for name in REQUIRED):
        parser.error('Existing model directory detected. Back up/move it manually; nothing was overwritten.')
    from huggingface_hub import snapshot_download
    with tempfile.TemporaryDirectory(prefix='intentbot-') as tmp:
        snapshot_download(repo_id=args.repo_id, revision=args.revision, repo_type='model',
                          local_dir=tmp, allow_patterns=[f'{name}/*' for name in REQUIRED])
        missing = [f'{name}/{file}' for name, files in REQUIRED.items() for file in files
                   if not (Path(tmp) / name / file).is_file()]
        if missing:
            raise RuntimeError('Incomplete model bundle: ' + ', '.join(missing))
        root.mkdir(parents=True, exist_ok=True)
        for name in REQUIRED:
            shutil.copytree(Path(tmp) / name, root / name)
    print(f'Model files copied to {root}. Verify trusted provenance and run application health checks.')


if __name__ == '__main__':
    main()
