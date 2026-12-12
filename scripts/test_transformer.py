import os
import subprocess
import sys
import tempfile
from pathlib import Path
import torch
import math
import importlib.util

engine = Path(__file__).resolve().parents[1] / 'internal/llm/engine.py'
env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUTF8='1')

def run(*args):
    return subprocess.check_output([sys.executable, str(engine), *map(str,args)], env=env, text=True, encoding='utf-8')

spec=importlib.util.spec_from_file_location('engine',engine)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
logits=torch.zeros(2,3,256)
targets=torch.zeros(2,3,dtype=torch.long)
assert abs(module.token_loss(logits,targets).item()-math.log(256))<1e-5
assert abs(module.perplexity(1)-math.e)<1e-10
assert module.perplexity(767)==float('inf')
assert module.perplexity(100)>module.perplexity(80)
try:
    module.token_loss(logits,targets.T)
    raise AssertionError('bad shape accepted')
except ValueError:
    pass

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
    project=root/'project'
    run('project-new',project,sample,'--preset','quick','--steps',2,'--batch',2,'--device','cpu','--threads',2)
    run('project-resume',project,'--steps',1,'--batch',2,'--device','cpu','--threads',2)
    assert torch.load(project/'model.pt',map_location='cpu',weights_only=True)['step']==3
    assert (project/'project.json').is_file() and (project/'metrics.csv').is_file()
    run('project-generate',project,'--prompt','Zora','--tokens',4,'--device','cpu')
    run('doctor','--device','cpu','--threads',2)
    print('Transformer and guided project prepare, train, flower logging, resume, metrics, diagnostics and inference passed.')
