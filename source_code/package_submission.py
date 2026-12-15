"""Create source-only archive; model weights and environments are excluded."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
root=Path(__file__).resolve().parent.parent
with ZipFile(root/'IntentBot_source_submission.zip','w',ZIP_DEFLATED) as archive:
    for folder in ['source_code','application']:
        for p in (root/folder).rglob('*'):
            if p.is_file() and not any(x in p.parts for x in ['__pycache__','.ipynb_checkpoints']) and p.suffix not in ['.safetensors','.pt','.pth','.bin','.joblib']:
                archive.write(p,p.relative_to(root))
    for name in ['README.md','STAGE1_RESULTS.md','STAGE2_RESULTS.md']:
        if (root/name).exists():archive.write(root/name,name)
print('Created source-only ZIP. No local_models directory is included.')
