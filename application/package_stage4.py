"""Package source/data/results without weights; preserve previous stage ZIP."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
ROOT=Path(__file__).resolve().parents[1]
target=ROOT/'IntentBot_stage4_source.zip'
with ZipFile(target,'w',ZIP_DEFLATED) as z:
    for folder in ['source_code','application']:
        for p in (ROOT/folder).rglob('*'):
            if not p.is_file() or any(x in p.parts for x in ['__pycache__','.ipynb_checkpoints']):continue
            if p.suffix in ['.safetensors','.pt','.pth','.bin','.joblib','.log']:continue
            z.write(p,p.relative_to(ROOT))
    for p in list(ROOT.glob('STAGE*_RESULTS.md'))+[ROOT/'README.md']:
        z.write(p,p.name)
with ZipFile(target) as z:
    assert not any(n.startswith('local_models/') or n.endswith(('.safetensors','.pt','.pth','.bin','.joblib')) for n in z.namelist())
print(target.name, 'verified: no model weights')
