"""Execute the Stage 3 notebook without running any training notebooks."""
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
path=Path(__file__).resolve().parent/'04_evaluation.ipynb'
b=nbformat.read(path,as_version=4)
km=KernelManager(kernel_name='python3')
km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
try:NotebookClient(b,timeout=600,km=km,resources={'metadata':{'path':str(path.parent)}}).execute()
finally:nbformat.write(b,path)
print('All Stage 3 cells executed successfully.')
