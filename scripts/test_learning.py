import csv
import importlib.util
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch

spec=importlib.util.spec_from_file_location('engine',Path(__file__).resolve().parents[1]/'internal/llm/engine.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
with tempfile.TemporaryDirectory() as d:
    p=Path(d)
    data=p/'data.bin'; data.write_bytes(b'print("hello")\n'*500)
    out=p/'model.pt'; metrics=p/'metrics.csv'
    args=SimpleNamespace(data=str(data),output=str(out),resume=None,device='cpu',threads=2,seed=42,context=16,width=32,heads=4,layers=1,batch=4,steps=100,accumulate=1,lr=.003,save_every=25,log_every=25,metrics=str(metrics),validate=True)
    m.train(args)
    with metrics.open() as f: rows=list(csv.DictReader(f))
    initial=float(rows[0]['loss']); final=float(rows[-1]['loss'])
    assert final<initial*.6,(initial,final)
    assert rows[-1]['validation_loss']
    print(f'CPU repeated-text learning: {initial:.4f} -> {final:.4f}; held-out repeated-text loss {rows[-1]["validation_loss"]}. This is not instruction generalization.')
    previous=out.read_bytes()
    state=m.load(out,torch.device('cpu'))
    for k,v in state['model'].items():
        if v.is_floating_point(): v.fill_(float('nan')); break
    bad=p/'bad.pt'; torch.save(state,bad)
    args.resume=str(bad); args.steps=1
    try: m.train(args); raise AssertionError('NaN checkpoint accepted')
    except FloatingPointError: pass
    assert out.read_bytes()==previous
    print('Non-finite loss detected; previous checkpoint retained.')
