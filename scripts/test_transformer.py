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
    corpus=root/'corpus'
    corpus.mkdir()
    (corpus/'b.txt').write_text('beta',encoding='utf-8')
    (corpus/'a.txt').write_text('alpha',encoding='utf-8')
    (corpus/'node_modules').mkdir()
    (corpus/'node_modules'/'ignored.txt').write_text('ignore',encoding='utf-8')
    ordered=root/'ordered.bin'
    run('prepare',corpus,ordered)
    assert ordered.read_bytes()==b'alpha\nbeta\n'
    logs = run('train','--data',data,'--output',model,'--context',16,'--width',16,'--heads',2,'--layers',1,'--batch',2,'--steps',4,'--device','cpu')
    assert '✿ TRAIN' in logs and '❀ TRAIN' in logs and '❁ TRAIN' in logs
    run('train','--data',data,'--output',model,'--resume',model,'--steps',2,'--device','cpu')
    assert torch.load(model,map_location='cpu',weights_only=True)['step'] == 6
    run('generate','--model',model,'--prompt','Zora','--tokens',10,'--device','cpu')
    project=root/'project'
    separate=root/'separate'
    run('project-new',separate,sample,'--preset','quick','--create-only')
    assert (separate/'project.json').is_file() and not (separate/'model.pt').exists()
    run('project-resume',separate,'--steps',1,'--batch',2,'--device','cpu','--threads',2)
    assert 'Steps: 1' in run('inspect-checkpoint','--model',separate/'model.pt')
    run('project-new',project,sample,'--preset','quick','--steps',2,'--batch',2,'--device','cpu','--threads',2)
    run('project-resume',project,'--steps',1,'--batch',2,'--device','cpu','--threads',2)
    assert torch.load(project/'model.pt',map_location='cpu',weights_only=True)['step']==3
    assert (project/'project.json').is_file() and (project/'metrics.csv').is_file()
    run('project-generate',project,'--prompt','Zora','--tokens',4,'--device','cpu')
    run('doctor','--device','cpu','--threads',2)
    assert 'MODEL STUDIO' in run('project-inspect',project)
    assert (project/'model.best.pt').is_file()
    run('project-generate',project,'--prompt','Zora','--tokens',4,'--temperature',0,'--best','--device','cpu')
    timed=root/'timed.pt'
    run('train','--data',data,'--output',timed,'--context',16,'--width',16,'--heads',2,'--layers',1,'--batch',2,'--minutes',0.0001,'--device','cpu','--threads',2)
    assert torch.load(timed,map_location='cpu',weights_only=True)['step'] >= 1
    print('Transformer and guided project prepare, train, flower logging, resume, metrics, diagnostics and inference passed.')
