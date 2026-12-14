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
import sys
import tempfile
import shutil
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F

FLOWER = ('✿', '❀', '❁', '❀')
FORMATS = set('txt md json jsonl csv tsv py go rs cs c cpp h hpp js ts jsx tsx java kt swift rb php lua sh ps1 sql html css dart zig r scala xml yaml yml toml'.split())
SKIP = {'.git', 'node_modules', 'bin', 'obj', 'target', 'dist', '__pycache__', 'venv', '.venv'}

def device_for(name):
    mps = getattr(torch.backends, 'mps', None)
    supported = {'cuda': torch.cuda.is_available(), 'mps': bool(mps and mps.is_available()), 'cpu': True}
    xpu = getattr(torch, 'xpu', None)
    if xpu is not None:
        supported['xpu'] = xpu.is_available()

    def probe(d):
        if not supported.get(d.type, False):
            raise ValueError(f'{d} unavailable; install compatible PyTorch and device drivers or use --device cpu')
        if d.type != 'cpu':
            with torch.inference_mode(False), torch.enable_grad():
                q = torch.randn(1, 2, 8, 8, device=d, requires_grad=True)
                F.scaled_dot_product_attention(q, q, q, is_causal=True).sum().backward()
        return d

    if name != 'auto':
        return probe(torch.device(name))
    for candidate in ('cuda', 'mps', 'xpu'):
        if supported.get(candidate):
            try:
                return probe(torch.device(candidate))
            except (RuntimeError, NotImplementedError, ValueError) as exc:
                print(f'DEVICE | {candidate} probe failed; trying fallback: {exc}', file=sys.stderr, flush=True)
    return torch.device('cpu')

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
    if source == output or (source.is_dir() and output.is_relative_to(source)):
        raise ValueError('Dataset output must be outside the input folder')
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp = output.with_suffix(output.suffix + '.partial')
    count = 0
    started = last = time.monotonic()
    print('✿ PREPARE | scanning dataset', flush=True)
    try:
        with tmp.open('wb') as dst:
            if source.is_file(): paths = [source]
            else:
                def walk():
                    for root,dirs,files in os.walk(source):
                        dirs[:]=sorted(d for d in dirs if not d.startswith('.') and d not in SKIP and not (Path(root)/d).is_symlink())
                        for name in sorted(files):
                            yield Path(root)/name
                paths=walk()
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

def replace_with_retry(src, dst):
    for attempt in range(9):
        try:
            os.replace(src,dst)
            return
        except OSError as exc:
            if not (isinstance(exc,PermissionError) or getattr(exc,'winerror',None) in (5,32,33)) or attempt==8:
                raise
            if attempt==0:
                print(f'CHECKPOINT | file temporarily locked; retrying {Path(dst).name}',flush=True)
            time.sleep(min(0.25*2**attempt,2.0))

def checkpoint_bytes(model):
    # AdamW needs two moment tensors for every parameter, even before step one.
    return 3*sum(t.numel()*t.element_size() for t in model.state_dict().values())+16*1024*1024

def require_checkpoint_space(path, required):
    p=Path(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    free=shutil.disk_usage(p.parent).free
    if free < required:
        raise OSError(f'Not enough free disk space at {p.parent}: need {required/2**30:.2f} GiB, available {free/2**30:.2f} GiB. Free space or choose another drive.')

def save(path, model, opt, config, step, metadata=None):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    required=checkpoint_bytes(model)
    require_checkpoint_space(p,required)
    tmp=None
    complete=False
    payload=dict(config=config,model=model.state_dict(),optimizer=opt.state_dict(),step=step,metadata=metadata or {})
    try:
        for legacy in (False,True):
            try:
                with tempfile.NamedTemporaryFile(mode='wb',dir=p.parent,prefix=p.stem+'.recovery-',suffix='.pt',delete=False) as stream:
                    tmp=Path(stream.name)
                    torch.save(payload,stream,_use_new_zipfile_serialization=not legacy)
                    stream.flush()
                    os.fsync(stream.fileno())
                break
            except RuntimeError as exc:
                if legacy or not any(s in str(exc).lower() for s in ('unexpected pos','pytorchstreamwriter','file write failed')):
                    raise
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
                    tmp=None
                require_checkpoint_space(p,required)
                print('CHECKPOINT WARNING | ZIP writer failed; retrying with legacy serializer.',file=sys.stderr,flush=True)
        complete=True
        replace_with_retry(tmp,p)
    except OSError as exc:
        if complete:
            raise OSError(f'Could not replace {p}; complete recovery checkpoint retained at {tmp}: {exc}') from exc
        raise
    finally:
        if tmp is not None and not complete:
            try:
                tmp.unlink(missing_ok=True)
            except OSError as exc:
                print(f'CHECKPOINT | could not remove incomplete file {tmp}: {exc}',file=sys.stderr,flush=True)

def load(path, device):
    return torch.load(path,map_location=device,weights_only=True)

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
        print(f'GPU {torch.cuda.get_device_name(d)} | free {free/2**30:.2f} / {total/2**30:.2f} GiB | BF16 {torch.cuda.is_bf16_supported()}',flush=True)
    elif d.type=='cpu':
        print('CPU mode. Compatible CUDA, ROCm, Metal or Intel XPU PyTorch is required for GPU training.',flush=True)

def perplexity(loss):
    return math.exp(loss) if loss < math.log(sys.float_info.max) else float('inf')

def token_loss(model,x,y):
    logits=model(x)
    if logits.shape != (*y.shape,256):
        raise ValueError('Logits and target dimensions do not match')
    return F.cross_entropy(logits.reshape(-1,256),y.reshape(-1),reduction='mean')

def best_path(path):
    p=Path(path)
    return p.with_name(p.stem+'.best'+p.suffix)

def train(a):
    if not math.isfinite(a.minutes) or a.minutes<0 or a.eval_batches<1 or a.seed<0:
        raise ValueError('Invalid duration, evaluation batches or seed')
    if a.steps is None: a.steps=sys.maxsize if a.minutes else 1000
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    if min(a.steps,a.accumulate,a.save_every,a.log_every) < 1 or min(a.batch,a.threads)<0 or not math.isfinite(a.lr) or a.lr <= 0:
        raise ValueError('Invalid training settings')
    d=device_for(a.device)
    configure(d,a.threads)
    config=dict(context=a.context,width=a.width,heads=a.heads,layers=a.layers)
    state=load(a.resume,'cpu') if a.resume else None
    if state: config=state['config']
    print('✿ LOAD | allocating transformer weights',flush=True)
    model=Transformer(**config).to(d)
    require_checkpoint_space(a.output,checkpoint_bytes(model))
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr, fused=(d.type=='cuda' and torch.version.hip is None))
    step=0
    stat=Path(a.data).stat()
    signature=dict(path=str(Path(a.data).resolve()),size=stat.st_size,mtime=stat.st_mtime_ns)
    metadata=dict(dataset=signature,best_validation=None)
    if state:
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); step=state['step']
        for group in opt.param_groups:
            group['lr']=a.lr
            group['fused']=(d.type=='cuda' and torch.version.hip is None)
        previous=state.get('metadata',{})
        if previous.get('dataset')==signature and best_path(a.output).is_file():
            metadata['best_validation']=previous.get('best_validation')
        del state
    context=config['context']; start_step=step
    bf16=d.type=='cuda' and torch.cuda.is_bf16_supported()
    batch_size=a.batch
    if batch_size==0:
        if d.type=='cuda':
            free,_=torch.cuda.mem_get_info(d)
            estimate=max(1,context*config['width']*config['layers']*96)
            batch_size=max(1,min(128,int(free*0.22/estimate)))
        else: batch_size=max(1,min(8, 2_000_000 // max(1,context*config['width']*config['layers'])))
    print(f'ZORA / TRANSFORMER | {d} | {sum(p.numel() for p in model.parameters()):,} parameters | context {context} | batch {batch_size} | CPU threads {torch.get_num_threads()} | precision {"BF16" if bf16 else "FP32/TF32"}',flush=True)
    if d.type=='cuda':
        print(f'GPU | {torch.cuda.get_device_name(d)}',flush=True)
    with open(a.data,'rb') as f:
        size=os.fstat(f.fileno()).st_size
        if size<=context: raise ValueError('Dataset must be longer than context')
        valid_size=int(size*0.05) if a.validate else 0
        if valid_size<=context or size-valid_size<=context: valid_size=0
        if a.validate:
            print(f'DATA | train {size-valid_size:,} bytes | held-out {valid_size:,} bytes',flush=True)
        with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
            def batch(n, validation=False, rng=None):
                lo=size-valid_size if validation else 0
                hi=size if validation else size-valid_size
                starts=[(rng or random).randrange(lo,hi-context) for _ in range(n)]
                raw=bytearray(b''.join(data[s:s+context+1] for s in starts))
                v=torch.frombuffer(raw,dtype=torch.uint8).reshape(n,context+1).long()
                if d.type=='cuda': v=v.pin_memory().to(d,non_blocking=True)
                else: v=v.to(d)
                return v[:,:-1],v[:,1:]
            if a.batch==0 and d.type=='cuda':
                while True:
                    try:
                        x,y=batch(batch_size)
                        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=bf16):
                            probe=token_loss(model,x,y)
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
            limit=a.minutes*60
            if a.validate and not valid_size:
                print('VALIDATION | dataset too small for separate holdout',flush=True)
            def validation_loss():
                rng=random.Random(193)
                model.eval()
                try:
                    with torch.inference_mode():
                        vals=[]
                        for _ in range(a.eval_batches):
                            vx,vy=batch(min(batch_size,8),True,rng)
                            vals.append(token_loss(model,vx,vy).item())
                        result=sum(vals)/len(vals)
                        if not math.isfinite(result): raise FloatingPointError('Non-finite validation loss')
                        return result
                finally:
                    model.train()
            log_file=None
            if a.metrics:
                try:
                    p=Path(a.metrics); p.parent.mkdir(parents=True,exist_ok=True)
                    header=not p.exists() or p.stat().st_size==0
                    log_file=p.open('a',newline='',encoding='utf-8')
                    writer=csv.writer(log_file)
                    if header: writer.writerow(['step','loss','perplexity','bytes_per_second','seconds','vram_gib','validation_loss'])
                except OSError as exc:
                    print(f'METRICS WARNING | CSV unavailable: {exc}',file=sys.stderr,flush=True)
                    if log_file:
                        try: log_file.close()
                        except OSError: pass
                    log_file=None
            saved_step=start_step if a.resume and Path(a.resume).resolve()==Path(a.output).resolve() else None
            save_error=None
            def save_latest():
                nonlocal saved_step, save_error
                try:
                    save(a.output,model,opt,config,step,metadata)
                except (OSError,RuntimeError) as exc:
                    save_error=exc
                    print(f'CHECKPOINT WARNING | step {step:,} not saved; last saved step: {saved_step}. Free disk space or check file permissions. Will retry: {exc}',file=sys.stderr,flush=True)
                    return False
                saved_step=step
                save_error=None
                print(f'❁ SAVE | step {step:,}',flush=True)
                return True
            stale_evals=0
            patience=getattr(a, 'early_stop', 0)
            try:
                for _ in range(a.steps):
                    opt.zero_grad(set_to_none=True)
                    losses=[]
                    for _ in range(a.accumulate):
                        x,y=batch(batch_size)
                        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=bf16):
                            loss=token_loss(model,x,y)
                        (loss/a.accumulate).backward()
                        losses.append(loss.detach())
                    loss_value=torch.stack(losses).mean().item()
                    if not math.isfinite(loss_value):
                        raise FloatingPointError('Non-finite loss; optimizer update cancelled')
                    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                    opt.step(); step+=1
                    now=time.monotonic(); elapsed=now-started; done=step-start_step
                    final=done==a.steps or (limit>0 and elapsed>=limit)
                    validate_now=bool(valid_size and (done==1 or step%a.save_every==0 or final))
                    validation=validation_loss() if validate_now else ''
                    if validation!='':
                        best=metadata['best_validation']
                        if best is None or validation < best:
                            stale_evals=0
                            candidate=dict(metadata,best_validation=validation)
                            try:
                                require_checkpoint_space(a.output,2*checkpoint_bytes(model))
                                save(best_path(a.output),model,opt,config,step,candidate)
                            except (OSError,RuntimeError) as exc:
                                print(f'CHECKPOINT WARNING | optional best save failed; training continues: {exc}',file=sys.stderr,flush=True)
                            else:
                                metadata=candidate
                                print(f'❁ BEST | validation {validation:.4f} | step {step:,}',flush=True)
                        else:
                            stale_evals += 1
                        if patience and stale_evals >= patience:
                            final = True
                            print(f'❁ EARLY STOP | no validation improvement for {stale_evals} evaluations', flush=True)
                    if step%a.log_every==0 or done==1 or final or validate_now:
                        rate=(step-last_step)*batch_size*context*a.accumulate/max(now-last,1e-9)
                        step_eta=elapsed*(a.steps-done)/done
                        eta=min(step_eta,max(0,limit-elapsed)) if limit else step_eta
                        fraction=min(1,max(done/a.steps,elapsed/limit if limit else 0))
                        vram=torch.cuda.memory_allocated(d)/2**30 if d.type=='cuda' else 0
                        peak=torch.cuda.max_memory_allocated(d)/2**30 if d.type=='cuda' else 0
                        mem=f' | VRAM {vram:.2f} GiB (peak {peak:.2f})' if d.type=='cuda' else ''
                        val=f' | val {validation:.4f}' if validation!='' else ''
                        bar='█'*int(fraction*16)+'░'*(16-int(fraction*16))
                        target=f'{elapsed:.0f}/{limit:.0f}s' if limit else f'{done:,}/{a.steps:,}'
                        print(f'{FLOWER[frame%4]} TRAIN {step:,} | {bar} {fraction:6.1%} {target} | loss {loss_value:.4f} | ppl {perplexity(loss_value):.2f} | grad {grad.item():.3f} | {rate:,.0f} byte-tok/s | ETA {eta:.1f}s{mem}{val}',flush=True)
                        if log_file:
                            try:
                                writer.writerow([step,loss_value,perplexity(loss_value),rate,elapsed,vram,validation])
                                log_file.flush()
                            except OSError as exc:
                                print(f'METRICS WARNING | disabling CSV logging: {exc}',file=sys.stderr,flush=True)
                                try: log_file.close()
                                except OSError: pass
                                log_file=None
                        last,last_step=now,step; frame+=1
                    if done==1 or step%a.save_every==0 or final:
                        save_latest()
                    if final or (limit and time.monotonic()-started>=limit): break
            except KeyboardInterrupt:
                print('Interrupted; saving last completed step.',flush=True)
            finally:
                if log_file:
                    try: log_file.close()
                    except OSError as exc: print(f'METRICS WARNING | {exc}',file=sys.stderr,flush=True)
            if saved_step!=step and not save_latest():
                raise OSError(f'Training reached step {step:,} but the final checkpoint could not be saved. Last saved step: {saved_step}. Previous checkpoint was preserved if present. {save_error}')
    print(f'Checkpoint: {a.output} | step {step}',flush=True)

PRESETS={
    'quick': dict(context=64,width=64,heads=4,layers=2),
    'balanced': dict(context=256,width=384,heads=6,layers=6),
    'large': dict(context=512,width=768,heads=12,layers=12)
}

def auto_preset(device, size):
    # Prefer smaller models for small corpora, regardless of GPU capacity.
    if device.type == 'cuda':
        free, _ = torch.cuda.mem_get_info(device)
        if size >= 100_000_000 and free >= 16 * 2**30:
            return 'large'
        if size >= 5_000_000 and free >= 4 * 2**30:
            return 'balanced'
    if device.type in ('mps', 'xpu') and size >= 5_000_000:
        return 'balanced'
    return 'quick'


@contextmanager
def project_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    lock = root / '.autotrain.lock'
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise ValueError(f'This model folder is already being used: {root}. Wait for the other training window. If Zora was force-closed, check that no training process is running before removing {lock.name}.') from exc
    try:
        yield
    finally:
        lock.rmdir()


def autotraining(a):
    root = Path(a.folder).expanduser().resolve()
    source = Path(a.source).expanduser().resolve() if a.source else None
    manifest = root / 'project.json'
    if source and source.is_dir() and (root == source or root.is_relative_to(source)):
        raise ValueError('Choose a model folder outside the dataset directory')
    if not manifest.is_file() and (source is None or not source.exists()):
        raise ValueError('Choose an existing dataset file or folder before starting a new model.')
    with project_lock(root):
        if manifest.exists():
            info = json.loads(manifest.read_text(encoding='utf-8'))
            if info.get('format') != 1:
                raise ValueError('Unsupported project format')
            if source is not None and Path(info['source']).resolve() != source:
                raise ValueError('Existing project uses a different dataset. Use a new model folder to train on that dataset.')
            if not (root / 'dataset.bin').is_file():
                raise ValueError('The saved dataset copy is missing. Restore dataset.bin from your backup or choose a new model folder; existing weights were left alone.')
            print('✿ AUTO | resuming existing project using its prepared dataset snapshot', flush=True)
            a.cmd = 'project-resume'
        else:
            a.cmd = 'project-new'
            a.preset = 'auto'
            a.create_only = False
        d = device_for(a.device)
        a.device = str(d)
        if a.steps is None and not a.minutes:
            a.steps = 1000
        if a.threads == 0 and d.type == 'cpu':
            available = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
            a.threads = max(1, min(8, available - 1))
        a.early_stop = 5
        a.save_every = min(a.save_every, 100)
        print(f'✿ AUTO | device {d} | model folder {root}', flush=True)
        project_unlocked(a, root)


def project(a):
    root=Path(a.folder).expanduser().resolve()
    if a.cmd not in ('project-new','project-resume'):
        return project_unlocked(a, root)
    if a.cmd=='project-resume' and not (root/'project.json').is_file():
        raise ValueError('Choose a saved Zora model folder with project.json.')
    with project_lock(root):
        return project_unlocked(a, root)


def project_unlocked(a, root):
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
        try:
            prepare(source,dataset)
        except ValueError as exc:
            if str(exc) == 'No usable data':
                raise ValueError('No readable training text was found. Pick a nonempty .txt or .jsonl file, or extract your dataset folder first.') from exc
            raise
        size = dataset.stat().st_size
        if a.preset == 'auto':
            a.preset = auto_preset(device_for(a.device), size)
            if size < 100_000:
                print('DATA WARNING | Small dataset: useful for experiments, not a general-purpose assistant.', flush=True)
        settings=PRESETS[a.preset].copy()
        # Reserve sufficient bytes for an independent validation window when possible.
        max_context = max(1, size // 20 - 1) if size >= 40 else size - 1
        if getattr(a, 'early_stop', 0):
            settings['context'] = min(settings['context'], max_context)
        else:
            settings['context']=min(settings['context'],size-1)
        info=dict(format=1,architecture=settings,preset=a.preset,source=str(source))
        tmp=manifest.with_suffix('.partial')
        tmp.write_text(json.dumps(info,indent=2),encoding='utf-8')
        os.replace(tmp,manifest)
        if a.create_only:
            print(f'Created model project: {root}. Choose Train Model to begin.',flush=True)
            return
    else:
        info=json.loads(manifest.read_text(encoding='utf-8'))
        if info.get('format')!=1: raise ValueError('Unsupported project format')
    if a.cmd=='project-inspect':
        print('✿ ZORA / MODEL STUDIO')
        print(f'PROJECT    {root}')
        print(f'PRESET     {info["preset"]}')
        print('MODEL      '+json.dumps(info['architecture'],sort_keys=True))
        for label,path in [('DATASET',dataset),('LATEST',model),('BEST',best_path(model)),('METRICS',metrics)]:
            print(f'{label:10} {path.stat().st_size:,} bytes | {path.name}' if path.is_file() else f'{label:10} not created')
        if metrics.is_file():
            last=None
            with metrics.open(encoding='utf-8',newline='') as stream:
                for row in csv.DictReader(stream): last=row
            if last: print('LATEST METRICS | '+' | '.join(f'{k}: {v}' for k,v in last.items() if v))
        return
    if a.cmd=='project-generate':
        a.model=str(best_path(model) if a.best else model)
        if not Path(a.model).is_file(): raise ValueError('No trained checkpoint. Train the model first.')
        return generate(a)
    for k,v in info['architecture'].items(): setattr(a,k,v)
    a.data=str(dataset); a.output=str(model); a.resume=str(model) if model.exists() else None
    a.metrics=str(metrics); a.validate=True
    print(f'✿ PROJECT | {root} | {info["preset"]}',flush=True)
    train(a)

@torch.inference_mode()
def generate(a):
    if a.tokens < 1 or not math.isfinite(a.temperature) or a.temperature < 0 or not 0<=a.top_k<=256 or a.seed<0: raise ValueError('Invalid generation settings')
    torch.manual_seed(a.seed)
    d=device_for(a.device); state=load(a.model,'cpu'); m=Transformer(**state['config']).to(d); m.load_state_dict(state['model']); m.eval()
    ids=list(a.prompt.encode('utf-8')) or [10]; start=len(ids)
    for _ in range(a.tokens):
        x=torch.tensor([ids[-m.context:]],device=d)
        logits=m(x)[0,-1]
        if a.temperature==0:
            ids.append(logits.argmax().item())
        else:
            logits=logits/a.temperature
            if a.top_k:
                values,indices=torch.topk(logits,a.top_k)
                ids.append(indices[torch.multinomial(F.softmax(values,dim=-1),1)].item())
            else:
                ids.append(torch.multinomial(F.softmax(logits,dim=-1),1).item())
    print(bytes(ids[start:]).decode('utf-8',errors='replace'))

def inspect_checkpoint(a):
    state=load(a.model,'cpu')
    config=state['config']
    model=Transformer(**config)
    model.load_state_dict(state['model'])
    print('CHECKPOINT | '+str(a.model))
    print('Architecture: '+json.dumps(config,sort_keys=True))
    print(f"Steps: {state['step']:,} | Parameters: {sum(p.numel() for p in model.parameters()):,}")

def training_options(s):
    s.add_argument('--minutes',type=float,default=0)
    s.add_argument('--eval-batches',type=int,default=4)
    s.add_argument('--seed',type=int,default=42)

def generation_options(s):
    s.add_argument('--top-k',type=int,default=0)
    s.add_argument('--seed',type=int,default=42)

def main():
    p=argparse.ArgumentParser(prog='zora llm'); sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('prepare'); s.add_argument('source'); s.add_argument('output'); s.set_defaults(run=lambda a:prepare(a.source,a.output))
    s=sub.add_parser('train'); s.add_argument('--data',required=True); s.add_argument('--output',required=True); s.add_argument('--resume'); s.add_argument('--device',default='auto'); s.add_argument('--lr',type=float,default=0.0003)
    for name,default in [('context',128),('width',128),('heads',4),('layers',4),('batch',4),('steps',None),('accumulate',1),('save-every',100),('log-every',1)]: s.add_argument('--'+name,type=int,default=default)
    s.add_argument('--threads',type=int,default=0); s.add_argument('--metrics'); s.add_argument('--validate',action='store_true')
    training_options(s); s.set_defaults(run=train)
    s=sub.add_parser('generate'); s.add_argument('--model',required=True); s.add_argument('--prompt',default=''); s.add_argument('--tokens',type=int,default=100); s.add_argument('--temperature',type=float,default=0.8); s.add_argument('--device',default='auto'); generation_options(s); s.set_defaults(run=generate)
    s=sub.add_parser('doctor'); s.add_argument('--device',default='auto'); s.add_argument('--threads',type=int,default=0); s.set_defaults(run=doctor)
    for name in ('project-new','project-resume'):
        s=sub.add_parser(name); s.add_argument('folder')
        if name=='project-new':
            s.add_argument('source'); s.add_argument('--preset',choices=PRESETS,default='balanced'); s.add_argument('--create-only',action='store_true')
        s.add_argument('--device',default='auto'); s.add_argument('--steps',type=int,default=None)
        s.add_argument('--batch',type=int,default=0); s.add_argument('--threads',type=int,default=0)
        s.add_argument('--accumulate',type=int,default=1); s.add_argument('--lr',type=float,default=0.0003)
        s.add_argument('--save-every',type=int,default=100); s.add_argument('--log-every',type=int,default=1); training_options(s); s.set_defaults(run=project)
    s=sub.add_parser('autotrain', help='Automatically prepare, size, train or resume a model project')
    s.add_argument('folder'); s.add_argument('source', nargs='?', help='Required for a new model. Omit to reuse the saved dataset.')
    s.add_argument('--device', default='auto')
    s.add_argument('--steps', type=int, default=None)
    s.add_argument('--batch', type=int, default=0)
    s.add_argument('--threads', type=int, default=0)
    s.add_argument('--accumulate', type=int, default=1)
    s.add_argument('--lr', type=float, default=0.0003)
    s.add_argument('--save-every', type=int, default=100)
    s.add_argument('--log-every', type=int, default=10)
    training_options(s); s.set_defaults(run=autotraining)
    s=sub.add_parser('project-generate'); s.add_argument('folder'); s.add_argument('--prompt',default=''); s.add_argument('--tokens',type=int,default=100); s.add_argument('--temperature',type=float,default=0.8); s.add_argument('--device',default='auto'); s.add_argument('--best',action='store_true'); generation_options(s); s.set_defaults(run=project)
    s=sub.add_parser('project-inspect'); s.add_argument('folder'); s.set_defaults(run=project)
    s=sub.add_parser('inspect-checkpoint'); s.add_argument('--model',required=True); s.set_defaults(run=inspect_checkpoint)
    a=p.parse_args()
    try:
        a.run(a)
    except (ValueError,OSError,KeyError,RuntimeError,FloatingPointError) as exc:
        print(f'ZORA ERROR: {exc}',file=sys.stderr)
        sys.exit(1)

if __name__=='__main__': main()
