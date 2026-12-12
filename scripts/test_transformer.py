import os
import subprocess
import sys
import tempfile
import importlib.util
from unittest.mock import patch
from pathlib import Path
import torch

engine = Path(__file__).resolve().parents[1] / 'internal/llm/engine.py'
env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUTF8='1')

def run(*args):
    return subprocess.check_output([sys.executable, str(engine), *map(str,args)], env=env, text=True, encoding='utf-8')

spec=importlib.util.spec_from_file_location('zora_engine',engine)
backend=importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)

with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    config=dict(context=8,width=8,heads=2,layers=1)
    model=backend.Transformer(**config)
    opt=torch.optim.AdamW(model.parameters())
    target=root/'model.best.pt'
    stale=root/'model.best.pt.partial'
    stale.write_bytes(b'old temporary data')
    actual_replace=os.replace
    attempts=[]
    def locked_once(src,dst):
        attempts.append(Path(src))
        if len(attempts)==1: raise PermissionError('simulated sharing violation')
        return actual_replace(src,dst)
    with patch.object(backend.os,'replace',side_effect=locked_once), patch.object(backend.time,'sleep'):
        backend.save(target,model,opt,config,1)
    assert len(attempts)==2 and attempts[0]==attempts[1] and attempts[0]!=stale
    assert stale.read_bytes()==b'old temporary data'
    assert torch.load(target,map_location='cpu',weights_only=True)['step']==1
    with patch.object(backend.os,'replace',side_effect=PermissionError('persistent lock')), patch.object(backend.time,'sleep'):
        try:
            backend.save(target,model,opt,config,2)
        except OSError as exc:
            assert 'recovery checkpoint retained' in str(exc)
        else:
            raise AssertionError('persistent lock not reported')
    recover=list(root.glob('model.best.recovery-*.pt'))
    assert len(recover)==1
    assert torch.load(recover[0],map_location='cpu',weights_only=True)['step']==2
    assert torch.load(target,map_location='cpu',weights_only=True)['step']==1
    print('Checkpoint retry, stale temporary isolation, and recovery passed.')

assert backend.device_for('cpu').type == 'cpu'
with patch.object(torch.cuda, 'is_available', return_value=False), patch.object(torch.backends.mps, 'is_available', return_value=False):
    if hasattr(torch, 'xpu'):
        with patch.object(torch.xpu, 'is_available', return_value=False):
            assert backend.device_for('auto').type == 'cpu'
    else:
        assert backend.device_for('auto').type == 'cpu'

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
