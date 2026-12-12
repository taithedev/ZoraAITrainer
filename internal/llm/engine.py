import argparse
import os
import random
import time
from pathlib import Path
import mmap
import math
import csv
import json
import gc
import tempfile
import torch
from torch import nn
from torch.nn import functional as F

FLOWER = ('✿', '❀', '❁', '❀')
FORMATS = set('txt md json jsonl csv tsv py go rs cs c cpp h hpp js ts jsx tsx java kt swift rb php lua sh ps1 sql html css dart zig r scala xml yaml yml toml'.split())
SKIP = {'.git', 'node_modules', 'bin', 'obj', 'target', 'dist', '__pycache__', 'venv', '.venv'}

def device_for(name):
    auto=name=='auto'
    if auto: name='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if name != 'auto':
        d = torch.device(name)
        if d.type == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA unavailable: install CUDA PyTorch and update NVIDIA drivers')
        if d.type == 'mps' and not torch.backends.mps.is_available():
            raise ValueError('Apple Metal unavailable')
        if d.type=='cuda':
            try:
                x=torch.ones(1,device=d); (x+x).item()
            except Exception as exc:
                if not auto: raise RuntimeError('CUDA kernel probe failed: check the driver and PyTorch build') from exc
                print('CUDA kernel probe failed; falling back to CPU',flush=True)
                return torch.device('cpu')
        return d

class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.n2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b,t,3,self.heads,c//self.heads).permute(2,0,3,1,4).unbind(0)
        x = x + self.out(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,t,c))
        return x + self.ff(self.n2(x))

class Transformer(nn.Module):
    def __init__(self, context, width, heads, layers):
        super().__init__()
        if min(context,width,heads,layers) < 1 or width % heads:
            raise ValueError('Positive dimensions required; width must be divisible by heads')
        self.context = context
        self.embed = nn.Embedding(256,width)
        self.position = nn.Embedding(context,width)
        self.blocks = nn.Sequential(*(Block(width,heads) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width,256,bias=False)
        self.head.weight = self.embed.weight
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None: nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.head(self.norm(self.blocks(self.embed(x) + self.position(torch.arange(x.size(1),device=x.device)))))

def prepare(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.exists(): raise ValueError('Dataset does not exist')
    if source == output: raise ValueError('Input and output must differ')
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp = output.with_suffix(output.suffix + '.partial')
    count = 0
    started = last = time.monotonic()
    print('✿ PREPARE | scanning dataset', flush=True)
    try:
        with tmp.open('wb') as dst:
            if source.is_file(): paths = [source]
            else:
                paths = (Path(root)/name for root,dirs,files in os.walk(source) for name in files if not any(p.startswith('.') or p in SKIP for p in Path(root).relative_to(source).parts))
            for p in paths:
                if p.resolve() in (output,tmp) or p.is_symlink() or p.name.startswith('.') or p.suffix.lower().lstrip('.') not in FORMATS or any(s in p.name.lower() for s in ('secret','credential','password','private_key','api_key')): continue
                with p.open('rb') as src:
                    while chunk := src.read(1024*1024): dst.write(chunk)
                dst.write(b'\n'); count += 1
                now = time.monotonic()
                if now-last >= 0.5:
                    print(f'{FLOWER[count%4]} PREPARE | {count:,} files | {dst.tell():,} bytes | {now-started:.1f}s', flush=True)
                    last = now
        if not count or tmp.stat().st_size < 2: raise ValueError('No usable data')
        os.replace(tmp,output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f'Prepared {count} files | {output.stat().st_size:,} bytes | {output}',flush=True)

def checkpoint_path(path):
    p=Path(str(path).strip().strip('"')).expanduser()
    return p/'model.pt' if p.is_dir() else p

def save(path, model, opt, config, step):
    p=checkpoint_path(path); p.parent.mkdir(parents=True,exist_ok=True)
    fd, name=tempfile.mkstemp(prefix='.zora-', suffix='.partial', dir=p.parent)
    tmp=Path(name)
    try:
        with os.fdopen(fd,'wb') as f:
            torch.save(dict(config=config,model=model.state_dict(),optimizer=opt.state_dict(),step=step,format='zora-byte-v1',python_rng=random.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(next(model.parameters()).device) if next(model.parameters()).is_cuda else None),f)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp,p)
    finally:
        tmp.unlink(missing_ok=True)

def token_loss(logits, targets):
    if logits.ndim != 3 or targets.ndim != 2 or logits.shape[:2] != targets.shape or logits.shape[-1] != 256:
        raise ValueError(f'Invalid logits/targets: {logits.shape} / {targets.shape}')
    return F.cross_entropy(logits.float().reshape(-1,256), targets.reshape(-1), reduction='mean')

def perplexity(loss):
    if not math.isfinite(loss): return float('nan') if math.isnan(loss) else float('inf')
    try: return math.exp(loss)
    except OverflowError: return float('inf')

def load(path, device):
    state=torch.load(checkpoint_path(path),map_location=device,weights_only=True)
    if state.get('format','zora-byte-v1')!='zora-byte-v1': raise ValueError('Not a raw-byte transformer checkpoint')
    return state

def configure(d, threads):
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    torch.set_num_threads(threads or (max(1, available-1) if d.type == 'cpu' else min(4,available)))
    torch.set_float32_matmul_precision('high')
    if d.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return available

def doctor(a):
    d=device_for(a.device)
    available=configure(d,a.threads)
    print(f'ZORA / SYSTEM | torch {torch.__version__} | device {d} | logical CPU {available} | threads {torch.get_num_threads()}',flush=True)
    if d.type=='cuda':
        free,total=torch.cuda.mem_get_info(d)
        print(f'GPU {torch.cuda.get_device_name(d)} | capability {torch.cuda.get_device_capability(d)} | free {free/2**30:.2f} / {total/2**30:.2f} GiB | BF16 {torch.cuda.is_bf16_supported()}',flush=True)
    elif d.type=='cpu':
        print('CPU mode. CUDA or Metal PyTorch is required for GPU training.',flush=True)

def train(a):
    if min(a.steps,a.accumulate,a.save_every,a.log_every) < 1 or min(a.batch,a.threads)<0 or (a.lr is not None and (not math.isfinite(a.lr) or not 0 < a.lr <= 0.01)):
        raise ValueError('Invalid training settings')
    d=device_for(a.device)
    configure(d,a.threads)
    random.seed(a.seed); torch.manual_seed(a.seed)
    a.output=str(checkpoint_path(a.output))
    if Path(a.data).resolve()==Path(a.output).resolve(): raise ValueError('Dataset and checkpoint must differ')
    config=dict(context=a.context,width=a.width,heads=a.heads,layers=a.layers)
    state=load(a.resume,d) if a.resume else None
    if state: config=state['config']
    print('✿ LOAD | allocating transformer weights',flush=True)
    model=Transformer(**config).to(d)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr if a.lr is not None else 0.0003, fused=(d.type=='cuda'))
    step=0
    if state:
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); step=state['step']
        for group in opt.param_groups:
            if a.lr is not None: group['lr']=a.lr
            group['fused']=(d.type=='cuda')
            group['foreach']=None
            if not math.isfinite(group['lr']) or not 0 < group['lr'] <= 0.01: raise ValueError('Unsafe checkpoint learning rate; supply --lr 0.0003')
        if 'python_rng' in state: random.setstate(state['python_rng'])
        if 'torch_rng' in state: torch.set_rng_state(state['torch_rng'].cpu())
        if d.type=='cuda' and state.get('cuda_rng') is not None: torch.cuda.set_rng_state(state['cuda_rng'].cpu(),d)
        del state
    context=config['context']; start_step=step
    bf16=d.type=='cuda' and torch.cuda.is_bf16_supported()
    batch_size=a.batch
    if batch_size==0:
        if d.type=='cuda':
            free,_=torch.cuda.mem_get_info(d)
            estimate=max(1,context*config['width']*config['layers']*96)
            batch_size=max(1,min(128,int(free*0.22/estimate)))
        else: batch_size=8 if d.type=='cpu' else 16
    print(f'ZORA / TRANSFORMER | {d} | {sum(p.numel() for p in model.parameters()):,} parameters | context {context} | batch {batch_size} | CPU threads {torch.get_num_threads()} | precision {"BF16" if bf16 else "FP32/TF32"}',flush=True)
    if d.type=='cuda':
        print(f'GPU | {torch.cuda.get_device_name(d)}',flush=True)
    with open(a.data,'rb') as f:
        size=os.fstat(f.fileno()).st_size
        if size<=context: raise ValueError('Dataset must be longer than context')
        valid_size=int(size*0.05) if a.validate else 0
        if valid_size<=context or size-valid_size<=context: valid_size=0
        if a.validate and not valid_size:
            print('VALIDATION unavailable: corpus too short for a held-out context',flush=True)
        if a.validate:
            print(f'DATA | train {size-valid_size:,} bytes | held-out {valid_size:,} bytes',flush=True)
        with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
            def batch(n, validation=False, rng=random):
                lo=size-valid_size if validation else 0
                hi=size if validation else size-valid_size
                starts=[rng.randrange(lo,hi-context) for _ in range(n)]
                raw=bytearray(b''.join(data[s:s+context+1] for s in starts))
                v=torch.frombuffer(raw,dtype=torch.uint8).reshape(n,context+1).long()
                if d.type=='cuda': v=v.pin_memory().to(d,non_blocking=True)
                else: v=v.to(d)
                return v[:,:-1],v[:,1:]
            if a.batch==0 and d.type=='cuda':
                while True:
                    try:
                        x,y=batch(batch_size,rng=random.Random(0))
                        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=bf16):
                            probe=token_loss(model(x),y)
                        probe.backward()
                        opt.zero_grad(set_to_none=True)
                        del x,y,probe
                        torch.cuda.synchronize(d)
                        break
                    except torch.OutOfMemoryError:
                        opt.zero_grad(set_to_none=True)
                        if batch_size<=1: raise
                    # clear failed probe references before retrying
                    x=y=probe=None
                    gc.collect()
                    torch.cuda.empty_cache()
                    batch_size=max(1,batch_size//2)
                    print(f'❀ TUNE | retrying microbatch {batch_size}',flush=True)
                print(f'✿ TUNE | calibrated batch {batch_size}',flush=True)
            model.train(); started=time.monotonic(); last=started; last_step=step; frame=0
            log_file=None
            if a.metrics:
                p=Path(a.metrics); p.parent.mkdir(parents=True,exist_ok=True)
                header=not p.exists() or p.stat().st_size==0
                log_file=p.open('a',newline='',encoding='utf-8')
                writer=csv.writer(log_file)
                if header: writer.writerow(['step','loss','perplexity','bytes_per_second','seconds','vram_gib','validation_loss'])
            try:
                for _ in range(a.steps):
                    opt.zero_grad(set_to_none=True)
                    losses=[]
                    for _ in range(a.accumulate):
                        x,y=batch(batch_size)
                        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=bf16):
                            loss=token_loss(model(x),y)
                        if not torch.isfinite(loss).item():
                            raise FloatingPointError(f'Non-finite loss at step {step+1}; previous checkpoint retained. Try a fresh model or lower --lr.')
                        (loss/a.accumulate).backward()
                        losses.append(loss.detach())
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                    opt.step(); step+=1
                    if step % a.log_every == 0 or step % a.save_every == 0 or step == start_step+1 or step==start_step+a.steps:
                        loss_sum=torch.stack(losses).mean().item()
                        now=time.monotonic()
                        rate=(step-last_step)*batch_size*context*a.accumulate/max(now-last,1e-9)
                        done=step-start_step
                        eta=(now-started)*(a.steps-done)/done
                        vram=torch.cuda.memory_allocated(d)/2**30 if d.type=='cuda' else 0
                        mem=f' | VRAM allocated {vram:.2f} GiB / reserved {torch.cuda.memory_reserved(d)/2**30:.2f} GiB | peak {torch.cuda.max_memory_allocated(d)/2**30:.2f} GiB' if d.type=='cuda' else ''
                        validation=''
                        if valid_size and (step % a.save_every==0 or done==a.steps):
                            model.eval()
                            with torch.no_grad():
                                rng=random.Random(42)
                                values=[]
                                for _ in range(4):
                                    vx,vy=batch(min(batch_size,8),True,rng)
                                    values.append(token_loss(model(vx),vy).item())
                                validation=sum(values)/len(values)
                            model.train()
                        val=f' | val {validation:.4f}' if validation!='' else ''
                        print(f'{FLOWER[frame%4]} TRAIN {step:,} | {done:,}/{a.steps:,} {done/a.steps:6.1%} | loss {loss_sum:.4f} | ppl {perplexity(loss_sum):.2f} | {rate:,.0f} byte-tok/s | ETA {eta:.1f}s{mem}{val}',flush=True)
                        if log_file:
                            writer.writerow([step,loss_sum,perplexity(loss_sum),rate,now-started,vram,validation])
                            log_file.flush()
                        last,last_step=now,step; frame+=1
                    if step % a.save_every == 0:
                        save(a.output,model,opt,config,step)
                        print(f'❁ SAVE | step {step:,}',flush=True)
            except torch.OutOfMemoryError as exc:
                raise RuntimeError('Out of memory: reduce --batch, --context, --width or --layers; use --accumulate to maintain effective batch size. Resume the last saved checkpoint if available.') from exc
            except KeyboardInterrupt:
                print('Interrupted; preserving the last complete on-disk checkpoint (if any).',flush=True)
                return
            finally:
                if log_file: log_file.close()
            save(a.output,model,opt,config,step)
    print(f'Checkpoint: {a.output} | step {step}',flush=True)

PRESETS={
    'quick': dict(context=64,width=64,heads=4,layers=2),
    'balanced': dict(context=256,width=384,heads=6,layers=6),
    'large': dict(context=512,width=768,heads=12,layers=12)
}

def project(a):
    root=Path(a.folder).expanduser().resolve()
    manifest=root/'project.json'
    dataset=root/'dataset.bin'
    model=root/'model.pt'
    metrics=root/'metrics.csv'
    if a.cmd=='project-new':
        source=Path(a.source).expanduser().resolve()
        if not source.exists(): raise ValueError('Dataset does not exist')
        if source.is_dir() and (root==source or root.is_relative_to(source)):
            raise ValueError('Choose a project folder outside the dataset folder')
        root.mkdir(parents=True,exist_ok=True)
        if any(p.exists() for p in (manifest,dataset,model,metrics)):
            raise ValueError('Project already exists or folder contains reserved files; choose another folder')
        prepare(source,dataset)
        settings=PRESETS[a.preset].copy()
        # Small corpora can still be used for functional testing.
        settings['context']=min(settings['context'],dataset.stat().st_size-1)
        info=dict(format=1,architecture=settings,preset=a.preset,source=str(source))
        tmp=manifest.with_suffix('.partial')
        tmp.write_text(json.dumps(info,indent=2),encoding='utf-8')
        os.replace(tmp,manifest)
    else:
        info=json.loads(manifest.read_text(encoding='utf-8'))
        if info.get('format')!=1: raise ValueError('Unsupported project format')
    if a.cmd=='project-generate':
        a.model=str(model)
        return generate(a)
    for k,v in info['architecture'].items(): setattr(a,k,v)
    a.data=str(dataset); a.output=str(model); a.resume=str(model) if model.exists() else None
    a.metrics=str(metrics); a.validate=True
    print(f'✿ PROJECT | {root} | {info["preset"]}',flush=True)
    train(a)

@torch.inference_mode()
def generate(a):
    if a.tokens < 1 or not math.isfinite(a.temperature) or a.temperature <= 0: raise ValueError('Invalid generation settings')
    d=device_for(a.device); state=load(a.model,d); m=Transformer(**state['config']).to(d); m.load_state_dict(state['model']); m.eval()
    ids=list(a.prompt.encode('utf-8')) or [10]; start=len(ids)
    for _ in range(a.tokens):
        x=torch.tensor([ids[-m.context:]],device=d); p=F.softmax(m(x)[0,-1]/a.temperature,dim=-1); ids.append(torch.multinomial(p,1).item())
    print(bytes(ids[start:]).decode('utf-8',errors='replace'))

def main():
    p=argparse.ArgumentParser(prog='zora llm'); sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('prepare'); s.add_argument('source'); s.add_argument('output'); s.set_defaults(run=lambda a:prepare(a.source,a.output))
    s=sub.add_parser('train'); s.add_argument('--data',required=True); s.add_argument('--output',required=True); s.add_argument('--resume'); s.add_argument('--device',default='auto'); s.add_argument('--lr',type=float,default=None)
    for name,default in [('context',128),('width',128),('heads',4),('layers',4),('batch',4),('steps',1000),('accumulate',1),('save-every',100),('log-every',1)]: s.add_argument('--'+name,type=int,default=default)
    s.add_argument('--threads',type=int,default=0); s.add_argument('--seed',type=int,default=42); s.add_argument('--metrics'); s.add_argument('--validate',action=argparse.BooleanOptionalAction,default=True)
    s.set_defaults(run=train)
    s=sub.add_parser('generate'); s.add_argument('--model',required=True); s.add_argument('--prompt',default=''); s.add_argument('--tokens',type=int,default=100); s.add_argument('--temperature',type=float,default=0.8); s.add_argument('--device',default='auto'); s.set_defaults(run=generate)
    s=sub.add_parser('doctor'); s.add_argument('--device',default='auto'); s.add_argument('--threads',type=int,default=0); s.set_defaults(run=doctor)
    for name in ('project-new','project-resume'):
        s=sub.add_parser(name); s.add_argument('folder')
        if name=='project-new':
            s.add_argument('source'); s.add_argument('--preset',choices=PRESETS,default='balanced')
        s.add_argument('--device',default='auto'); s.add_argument('--steps',type=int,default=1000)
        s.add_argument('--batch',type=int,default=0); s.add_argument('--threads',type=int,default=0); s.add_argument('--seed',type=int,default=42)
        s.add_argument('--accumulate',type=int,default=1); s.add_argument('--lr',type=float,default=None)
        s.add_argument('--save-every',type=int,default=100); s.add_argument('--log-every',type=int,default=1); s.set_defaults(run=project)
    s=sub.add_parser('project-generate'); s.add_argument('folder'); s.add_argument('--prompt',default=''); s.add_argument('--tokens',type=int,default=100); s.add_argument('--temperature',type=float,default=0.8); s.add_argument('--device',default='auto'); s.set_defaults(run=project)
    from instruction import register
    register(sub)
    a=p.parse_args(); a.run(a)

if __name__=='__main__': main()
