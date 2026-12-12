import os
import subprocess
import sys
import tempfile
from pathlib import Path
import torch

engine = Path(__file__).resolve().parents[1] / 'internal/llm/engine.py'
env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUTF8='1')

def run(*args):
    return subprocess.check_output([sys.executable, str(engine), *map(str,args)], env=env, text=True, encoding='utf-8')

with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    sample = root / 'sample.txt'
    sample.write_text('Zora trains a transformer.\n' * 80, encoding='utf-8')
    data, model = root/'dataset.bin', root/'model.pt'
    run('prepare', sample, data)
    logs = run('train','--data',data,'--output',model,'--context',16,'--width',16,'--heads',2,'--layers',1,'--batch',2,'--steps',4,'--device','cpu')
    assert '✿ TRAIN' in logs and '❀ TRAIN' in logs and '❁ TRAIN' in logs
    run('train','--data',data,'--output',model,'--resume',model,'--steps',2,'--device','cpu')
    assert torch.load(model,map_location='cpu',weights_only=True)['step'] == 6
    run('generate','--model',model,'--prompt','Zora','--tokens',10,'--device','cpu')
    print('Transformer prepare, train, flower logging, resume, and inference passed.')
