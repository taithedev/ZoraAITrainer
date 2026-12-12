import argparse
import os
import random
import time
from pathlib import Path
import mmap
import math
import torch
from torch import nn
from torch.nn import functional as F

FLOWER = ('✿', '❀', '❁', '❀')
FORMATS = set('txt md json jsonl csv tsv py go rs cs c cpp h hpp js ts jsx tsx java kt swift rb php lua sh ps1 sql html css dart zig r scala xml yaml yml toml'.split())
SKIP = {'.git', 'node_modules', 'bin', 'obj', 'target', 'dist', '__pycache__', 'venv', '.venv'}

def device_for(name):
    if name != 'auto':
        return torch.device(name)
    return torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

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
        if not count or tmp.stat().st_size < 2: raise ValueError('No usable data')
        os.replace(tmp,output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f'Prepared {count} files | {output.stat().st_size:,} bytes | {output}',flush=True)

def save(path, model, opt, config, step):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.partial')
    torch.save(dict(config=config,model=model.state_dict(),optimizer=opt.state_dict(),step=step),tmp)
    os.replace(tmp,p)

def load(path, device):
    return torch.load(path,map_location=device,weights_only=True)

def train(a):
    if min(a.batch,a.steps,a.accumulate,a.save_every,a.log_every) < 1 or not math.isfinite(a.lr) or a.lr <= 0: raise ValueError('Training settings must be positive')
    d=device_for(a.device)
    config=dict(context=a.context,width=a.width,heads=a.heads,layers=a.layers)
    state=load(a.resume,d) if a.resume else None
    if state: config=state['config']
    model=Transformer(**config).to(d)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    step=0
    if state:
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); step=state['step']
        for group in opt.param_groups: group['lr']=a.lr
    context=config['context']; start_step=step
    print(f'ZORA / TRANSFORMER | {d} | {sum(p.numel() for p in model.parameters()):,} parameters | context {context}',flush=True)
    with open(a.data,'rb') as f:
        if os.fstat(f.fileno()).st_size <= context: raise ValueError('Dataset must be longer than context')
        with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
            def batch():
                starts=[random.randrange(len(data)-context) for _ in range(a.batch)]
                v=torch.tensor([list(data[s:s+context+1]) for s in starts],dtype=torch.long,device=d)
                return v[:,:-1],v[:,1:]
            model.train(); started=time.monotonic(); last=started; last_step=step; frame=0
            try:
                for _ in range(a.steps):
                    opt.zero_grad(set_to_none=True); loss_sum=0.0
                    for _ in range(a.accumulate):
                        x,y=batch()
                        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=d.type=='cuda' and torch.cuda.is_bf16_supported()):
                            loss=F.cross_entropy(model(x).reshape(-1,256),y.reshape(-1))
                        if not torch.isfinite(loss): raise FloatingPointError('Non-finite loss')
                        (loss/a.accumulate).backward(); loss_sum+=loss.item()/a.accumulate
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); step+=1
                    if step % a.log_every == 0 or step == start_step+1:
                        now=time.monotonic(); rate=(step-last_step)*a.batch*context*a.accumulate/max(now-last,1e-9)
                        mem=f' | VRAM {torch.cuda.memory_allocated(d)/2**30:.2f} GiB' if d.type=='cuda' else ''
                        print(f'{FLOWER[frame%4]} TRAIN {step:,} | loss {loss_sum:.4f} | ppl {math.exp(min(loss_sum,80)):.2f} | {rate:,.0f} byte-tok/s | {now-started:.1f}s{mem}',flush=True)
                        last,last_step=now,step; frame+=1
                    if step % a.save_every == 0: save(a.output,model,opt,config,step)
            except KeyboardInterrupt:
                print('Interrupted; saving last weights.',flush=True)
            save(a.output,model,opt,config,step)
    print(f'Checkpoint: {a.output} | step {step}',flush=True)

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
    s=sub.add_parser('train'); s.add_argument('--data',required=True); s.add_argument('--output',required=True); s.add_argument('--resume'); s.add_argument('--device',default='auto'); s.add_argument('--lr',type=float,default=0.0003)
    for name,default in [('context',128),('width',128),('heads',4),('layers',4),('batch',4),('steps',1000),('accumulate',1),('save-every',100),('log-every',1)]: s.add_argument('--'+name,type=int,default=default)
    s.set_defaults(run=train)
    s=sub.add_parser('generate'); s.add_argument('--model',required=True); s.add_argument('--prompt',default=''); s.add_argument('--tokens',type=int,default=100); s.add_argument('--temperature',type=float,default=0.8); s.add_argument('--device',default='auto'); s.set_defaults(run=generate)
    a=p.parse_args(); a.run(a)

if __name__=='__main__': main()
