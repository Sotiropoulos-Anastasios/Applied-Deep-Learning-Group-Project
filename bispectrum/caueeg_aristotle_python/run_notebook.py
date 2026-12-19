"""Execute a notebook without a browser; preserve completed cells and periodic partial outputs."""
import argparse, os, sys, time
from pathlib import Path
from datetime import datetime
import nbformat
from nbclient import NotebookClient

p=argparse.ArgumentParser()
p.add_argument('notebook',type=Path)
p.add_argument('--output-dir',type=Path,default=None)
p.add_argument('--kernel',default='python3')
a=p.parse_args()
source=a.notebook.resolve(); code=source.parent
outroot=a.output_dir or code.parent/'local_runs'
job=os.environ.get('SLURM_JOB_ID','interactive')
stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
outdir=outroot/f'{source.stem}_{job}_{stamp}';outdir.mkdir(parents=True,exist_ok=False)
output=outdir/f'{source.stem}_executed.ipynb'
nb=nbformat.read(source,as_version=4)
for c in nb.cells:
    if c.cell_type=='code': c.outputs=[];c.execution_count=None
os.environ.setdefault('CAUEEG_ANALYSIS_DIR',str(outdir/'analysis'))
# A separate copy, never overwrite the editable notebook.
def save():
    tmp=output.with_suffix('.tmp')
    nbformat.write(nb,tmp);tmp.replace(output)

class PersistentClient(NotebookClient):
    last_save=0.
    def process_message(self,msg,cell,cell_index):
        result=super().process_message(msg,cell,cell_index)
        if msg['msg_type']=='stream':
            print(msg['content'].get('text',''),end='',flush=True,file=sys.stderr if msg['content'].get('name')=='stderr' else sys.stdout)
        if time.monotonic()-self.last_save>=60 and msg['msg_type'] in ('stream','display_data','execute_result'):
            save();self.last_save=time.monotonic()
        return result

print('Executed notebook:',output,flush=True)
save()
client=PersistentClient(nb,timeout=None,kernel_name=a.kernel,resources={'metadata':{'path':str(code)}},
                        on_cell_executed=lambda **kw:save(),on_cell_error=lambda **kw:save())
try:
    client.execute()
except BaseException:
    print('Execution interrupted or failed; preserving available output:',output,flush=True)
    raise
finally:
    save()
print('Notebook completed:',output,flush=True)
