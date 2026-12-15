"""Execute every cell and save outputs to the original notebook."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
import sys

path = Path(__file__).resolve().parent / '01_data_preprocessing.ipynb'
notebook = nbformat.read(path, as_version=4)
manager = KernelManager(kernel_name='python3')
manager.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
client = NotebookClient(notebook, timeout=600, km=manager, resources={'metadata': {'path': str(path.parent)}})
try:
    client.execute()
finally:
    nbformat.write(notebook, path)
print('Executed all notebook cells successfully.')
