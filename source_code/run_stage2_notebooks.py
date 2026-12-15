from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
base=Path(__file__).resolve().parent
for name in ['02_baseline.ipynb','03_distilbert.ipynb']:
    path=base/name;book=nbformat.read(path,as_version=4)
    manager=KernelManager(kernel_name='python3')
    manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
    try:NotebookClient(book,timeout=3600,km=manager,resources={'metadata':{'path':str(base)}}).execute()
    finally:nbformat.write(book,path)
    print(name,'executed successfully',flush=True)
