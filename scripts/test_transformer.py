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
    real_save=torch.save
    calls=[]
    def broken_zip(payload,stream,**kwargs):
        calls.append(kwargs['_use_new_zipfile_serialization'])
        if calls[-1]:
            stream.write(b'incomplete')
            raise RuntimeError('unexpected pos 545610304 vs 545610192')
        return real_save(payload,stream,**kwargs)
    with patch.object(backend.torch,'save',side_effect=broken_zip):
        backend.save(target,model,opt,config,3)
    assert calls==[True,False]
    assert backend.load(target,'cpu')['step']==3
    assert len(list(root.glob('model.best.recovery-*.pt')))==1
    with patch.object(backend.shutil,'disk_usage',return_value=type('Disk',(),{'free':1})()):
        try:
            backend.save(target,model,opt,config,4)
        except OSError as exc:
            assert 'Not enough free disk space' in str(exc)
        else:
            raise AssertionError('low disk space not detected')
    assert backend.load(target,'cpu')['step']==3
    print('Checkpoint retry, stale temporary isolation, recovery, ZIP fallback and disk guard passed.')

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

# AutoTrain: actual learning, automatic selection, checkpoint resume, and source mismatch protection.
with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    source = root / 'train.txt'
    source.write_text('abcabcabcabc\n' * 200, encoding='utf-8')
    project = root / 'auto model'
    logs = run('autotrain', project, source, '--steps', 60, '--batch', 4,
               '--device', 'cpu', '--threads', 2, '--save-every', 20)
    state = backend.load(project / 'model.pt', 'cpu')
    assert state['step'] == 60
    assert 'AUTO |' in logs and 'BEST |' in logs
    assert (project / 'metrics.csv').exists()
    assert not (project / '.autotrain.lock').exists()
    # Verify that the learned distribution actually improves on held-out repetitive text.
    torch.set_num_threads(2)
    torch.manual_seed(42)
    initial = backend.Transformer(**state['config'])
    learned = backend.Transformer(**state['config'])
    learned.load_state_dict(state['model'])
    context = state['config']['context']
    data = (project / 'dataset.bin').read_bytes()
    seq = torch.tensor([list(data[-context-1:])], dtype=torch.long)
    with torch.inference_mode():
        before = backend.token_loss(initial, seq[:, :-1], seq[:, 1:]).item()
        after = backend.token_loss(learned, seq[:, :-1], seq[:, 1:]).item()
    assert after < before - 0.5, (before, after)
    run('autotrain', project, source, '--steps', 2, '--batch', 4, '--device', 'cpu', '--threads', 2)
    assert backend.load(project / 'model.pt', 'cpu')['step'] == 62
    other = root / 'other.txt'
    other.write_text('different data', encoding='utf-8')
    rejected = subprocess.run([sys.executable, str(engine), 'autotrain', str(project), str(other)],
                              env=env, capture_output=True, text=True, encoding='utf-8')
    assert rejected.returncode != 0 and 'different dataset' in rejected.stderr
    assert backend.load(project / 'model.pt', 'cpu')['step'] == 62
    source.unlink()
    run('autotrain', project, source, '--steps', 1, '--batch', 2, '--device', 'cpu', '--threads', 2)
    run('autotrain', project, '--steps', 1, '--batch', 2, '--device', 'cpu', '--threads', 2)
    assert backend.load(project/'model.pt', 'cpu')['step']==64
    lock=project/'.autotrain.lock'
    lock.mkdir()
    for args in (('autotrain', project), ('project-resume', project)):
        conflicts=subprocess.run([sys.executable, str(engine), *map(str,args)], env=env, capture_output=True, text=True, encoding='utf-8')
        assert conflicts.returncode != 0 and 'already being used' in conflicts.stderr
    lock.rmdir()
    assert backend.load(project/'model.pt', 'cpu')['step']==64
    print(f'AutoTrain learning verified: held-out loss {before:.3f} -> {after:.3f}; resume and source guard passed.')

# A transient failure in the primary checkpoint must not abort training.
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    data=root/'data.bin'
    data.write_bytes(b'abcabcabc\n'*100)
    target=root/'model.pt'
    real_save=backend.save
    attempted=[]
    def fail_first(path,*args,**kwargs):
        attempted.append(Path(path))
        if len(attempted)==1:
            raise RuntimeError('unexpected pos 545610304 vs 545610192')
        return real_save(path,*args,**kwargs)
    with patch.object(backend,'save',side_effect=fail_first), patch.object(sys,'argv',
            ['engine.py','train','--data',str(data),'--output',str(target),'--context','8','--width','8',
             '--heads','2','--layers','1','--batch','2','--steps','3','--save-every','1','--device','cpu','--threads','2']):
        backend.main()
    assert len(attempted)>=3
    assert backend.load(target,'cpu')['step']==3
    print('Transient primary checkpoint failure recovery passed.')
