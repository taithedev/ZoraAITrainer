"""Optional pretrained coding-model instruction tuning. Raw byte checkpoints are separate."""
import ast
import difflib
import hashlib
import json
import math
import os
import random
import re
import tempfile
import time
from pathlib import Path
import torch

FIELDS = ('language', 'question', 'answer', 'explanation')
HEADER = re.compile(r'^### (Language|Question|Answer|Explanation|End)(?:(?:[ \t]*:[ \t]*|[ \t]+)(.*))?[ \t]*$')
LANGUAGES = {'py': 'python', 'csharp': 'c#', 'cs': 'c#', 'c sharp': 'c#'}

def record(obj, where):
    if not isinstance(obj, dict):
        raise ValueError(f'{where}: expected an object')
    values = {k: obj.get(k, '') for k in FIELDS}
    values['question'] = obj.get('question', obj.get('instruction', ''))
    values['answer'] = obj.get('answer', obj.get('output', ''))
    if any(not isinstance(v, str) for v in values.values()):
        raise ValueError(f'{where}: fields must be strings')
    for k in FIELDS[:3]:
        if not values[k].strip():
            raise ValueError(f'{where}: missing {k}')
    values['language'] = LANGUAGES.get(values['language'].strip().lower(), values['language'].strip().lower())
    return values

def parse_text(text, source):
    obj, field, lines, start = {}, None, [], 0
    def finish():
        if field is not None:
            obj[field] = ''.join(lines).removesuffix('\n')
    for n, line in enumerate(text.splitlines(keepends=True), 1):
        m = HEADER.fullmatch(line.rstrip('\r\n'))
        if not m:
            if field is None:
                if line.strip(): raise ValueError(f'{source}:{n}: expected ### Language')
            else:
                lines.append(line)
            continue
        key, inline = m.group(1).lower(), m.group(2)
        finish()
        if key == 'end':
            if field not in ('answer', 'explanation') or inline and inline.strip():
                raise ValueError(f'{source}:{n}: unexpected End')
            yield record(obj, f'{source}:{start}')
            obj, field, lines = {}, None, []
            continue
        expected = {None: 'language', 'language': 'question', 'question': 'answer', 'answer': 'explanation'}.get(field)
        if key != expected:
            raise ValueError(f'{source}:{n}: expected {expected or "End"}, got {key}')
        if key == 'language': start = n
        field, lines = key, [inline + '\n'] if inline is not None else []
    if field is not None:
        raise ValueError(f'{source}:{start}: missing ### End')

def records(path):
    path = Path(path)
    data = path.read_text(encoding='utf-8-sig')
    if path.suffix.lower() == '.jsonl':
        for n, line in enumerate(data.splitlines(), 1):
            if not line.strip(): continue
            try: obj = json.loads(line)
            except json.JSONDecodeError as exc: raise ValueError(f'{path}:{n}: {exc.msg}') from exc
            yield record(obj, f'{path}:{n}')
    elif path.suffix.lower() == '.txt':
        yield from parse_text(data, path)
    else:
        raise ValueError('Instruction dataset must be a JSONL or structured TXT file')

def normalized(value):
    value = re.sub(r'''(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')''', ' STRING ', value.lower())
    return tuple(re.findall(r'\w+|[^\w\s]', re.sub(r'\b\d+(?:\.\d+)?\b', ' NUMBER ', value)))

def split_examples(items, fraction=0.1, seed=42):
    if not 0 < fraction < 1: raise ValueError('Validation fraction must be between zero and one')
    unique, seen = [], set()
    duplicates = 0
    for r in items:
        key = (r['language'],r['question'],r['answer'])
        if key in seen:
            duplicates += 1
            continue
        seen.add(key); unique.append(r)
    parent = list(range(len(unique)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def union(i,j):
        parent[root(i)] = root(j)
    # Exact and normalized matches are grouped; token-overlap candidates catch
    # many near duplicates. Semantic paraphrases are not guaranteed to match.
    index = {}
    exact = {}
    signatures = []
    for i,r in enumerate(unique):
        sig = [normalized(r[k]) for k in ('question','answer')]
        signatures.append(sig)
        for kind,tokens in enumerate(sig):
            key = (kind,tokens)
            if key in exact: union(i,exact[key])
            else: exact[key] = i
            grams = set(zip(tokens,tokens[1:],tokens[2:]))
            candidates = set()
            for gram in grams:
                candidates.update(index.get((kind,gram),()))
            for j in candidates:
                other = signatures[j][kind]
                if min(len(tokens),len(other))/max(1,len(tokens),len(other)) >= .8 and difflib.SequenceMatcher(None,tokens,other,autojunk=False).ratio() >= .85:
                    union(i,j)
            for gram in grams:
                index.setdefault((kind,gram),[]).append(i)
    groups = {}
    for i,r in enumerate(unique): groups.setdefault(root(i),[]).append(r)
    groups = list(groups.values())
    if len(groups) < 2: raise ValueError('Need at least two independent example groups for held-out validation')
    random.Random(seed).shuffle(groups)
    valid = []
    while len(groups)>1 and len(valid)<max(1,round(len(unique)*fraction)):
        valid.extend(groups.pop())
    train = [r for group in groups for r in group]
    return train,valid,duplicates

def write_json(path, obj):
    p = Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp = tempfile.mkstemp(prefix='.zora-',dir=p.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(obj,f,ensure_ascii=False,indent=2)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp,p)
    finally:
        Path(tmp).unlink(missing_ok=True)

def prepare(a):
    if Path(a.source).resolve()==Path(a.output).resolve():
        raise ValueError('Input and output must differ')
    tr,va,dup=split_examples(records(a.source),a.validation_fraction,a.seed)
    write_json(a.output,dict(format='zora-instruction-v1',train=tr,validation=va))
    print(f'✿ INSTRUCTIONS | train {len(tr)} | held-out {len(va)} | exact duplicates removed {dup} | {a.output}',flush=True)

def dataset(path):
    obj=json.loads(Path(path).read_text(encoding='utf-8'))
    if obj.get('format')!='zora-instruction-v1': raise ValueError('Use instruction-prepare first; raw byte datasets are incompatible')
    return obj

def messages(r):
    return [{'role':'user','content':f"Language: {r['language']}\n{r['question']}"}]

def prompt_ids(tokenizer,r):
    return tokenizer.apply_chat_template(messages(r),tokenize=True,add_generation_prompt=True)

def encode(tokenizer,r,max_length):
    prefix=prompt_ids(tokenizer,r)
    full=tokenizer.apply_chat_template(messages(r)+[{'role':'assistant','content':r['answer']}],tokenize=True,add_generation_prompt=False)
    if full[:len(prefix)]!=prefix or len(full)<=len(prefix):
        raise ValueError('Chat template does not provide an identical assistant prefix; choose a compatible instruct model')
    eos=tokenizer.eos_token_id
    if eos is None: raise ValueError('Model tokenizer has no EOS token')
    answer=full[len(prefix):]
    if eos in answer: answer=answer[:answer.index(eos)+1]
    else: answer.append(eos)
    ids=prefix+answer
    if len(ids)>max_length:
        raise ValueError(f'Example requires {len(ids)} tokens, exceeding --max-length {max_length}; refusing to truncate the answer')
    return dict(input_ids=ids,labels=[-100]*len(prefix)+answer)

def collate(examples,pad_id):
    n=max(len(x['input_ids']) for x in examples)
    ids,labels,masks=[],[],[]
    for x in examples:
        missing=n-len(x['input_ids'])
        ids.append(x['input_ids']+[pad_id]*missing)
        labels.append(x['labels']+[-100]*missing)
        masks.append([1]*len(x['input_ids'])+[0]*missing)
    return dict(input_ids=torch.tensor(ids),labels=torch.tensor(labels),attention_mask=torch.tensor(masks))

def hf():
    try:
        import transformers
        import accelerate
    except ImportError as exc:
        raise RuntimeError('Install optional dependencies: python -m pip install "transformers>=4.48,<5" "accelerate>=1.2,<2"') from exc
    return transformers

def hardware(name):
    if name=='auto': name='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if name=='cuda':
        if not torch.cuda.is_available(): raise ValueError('CUDA is not accessible to this PyTorch installation')
        try:
            x=torch.ones(1,device='cuda'); (x+x).item()
        except Exception as exc: raise RuntimeError('CUDA kernel probe failed; use --device cpu or install a compatible PyTorch build') from exc
        free,total=torch.cuda.mem_get_info()
        print(f'GPU {torch.cuda.get_device_name()} | capability {torch.cuda.get_device_capability()} | free {free/2**30:.2f}/{total/2**30:.2f} GiB',flush=True)
    if name=='mps' and not torch.backends.mps.is_available(): raise ValueError('MPS unavailable')
    return torch.device(name)

def tokenizer_for(h,model,revision=None):
    tok=h.AutoTokenizer.from_pretrained(model,revision=revision,trust_remote_code=False)
    if not tok.chat_template or tok.eos_token_id is None: raise ValueError('Select an instruct model with a native chat template and EOS')
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    return tok

def train(a):
    h=hf(); d=hardware(a.device)
    if min(a.steps,a.batch,a.accumulate,a.max_length,a.save_every)<1 or not math.isfinite(a.lr) or not 0<a.lr<=.001:
        raise ValueError('Invalid settings; use a conservative instruction learning rate')
    # Trainer chooses its own accelerator. Reject mismatches instead of claiming a device that is not used.
    if d.type=='mps' and torch.cuda.is_available(): raise ValueError('Select CPU or CUDA on this machine')
    if a.mode=='qlora' and (d.type!='cuda' or torch.cuda.get_device_capability()[0]<6):
        raise ValueError('QLoRA requires a compatible CUDA GPU and bitsandbytes installation')
    root=Path(a.output)
    if root.exists() and not root.is_dir(): raise ValueError('Instruction output must be a directory, not a byte checkpoint')
    if not a.resume and root.exists() and any(root.iterdir()): raise ValueError('Output directory is not empty; use --resume or choose another directory')
    root.mkdir(parents=True,exist_ok=True)
    manifest=dataset(a.data)
    tok=tokenizer_for(h,a.model,a.revision)
    tr=[encode(tok,r,a.max_length) for r in manifest['train']]
    va=[encode(tok,r,a.max_length) for r in manifest['validation']]
    settings=dict(format='zora-hf-instruction-v1',model=a.model,revision=a.revision,mode=a.mode,max_length=a.max_length,data_sha256=hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),seed=a.seed,batch=a.batch,accumulate=a.accumulate,lr=a.lr,steps=a.steps,save_every=a.save_every)
    meta=root/'zora_instruction.json'
    if a.resume:
        if not meta.is_file() or json.loads(meta.read_text(encoding='utf-8'))!=settings: raise ValueError('Resume settings differ; use the original training arguments')
        if not (Path(a.resume)/'trainer_state.json').is_file(): raise ValueError('Resume must point to a Trainer checkpoint directory')
        if Path(a.resume).resolve().parent!=root.resolve(): raise ValueError('Resume checkpoint must belong to this output directory')
    kwargs=dict(revision=a.revision,trust_remote_code=False)
    if a.mode=='qlora':
        try: import bitsandbytes
        except ImportError as exc: raise RuntimeError('Install a compatible bitsandbytes package for QLoRA') from exc
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs.update(quantization_config=h.BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype),device_map={'':0})
    elif d.type=='cuda' and a.mode=='lora':
        kwargs.update(torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32)
    h.set_seed(a.seed)
    model=h.AutoModelForCausalLM.from_pretrained(a.model,**kwargs)
    if a.max_length>getattr(model.config,'max_position_embeddings',a.max_length):
        raise ValueError('Requested length exceeds model context')
    if a.mode!='full':
        try: from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
        except ImportError as exc: raise RuntimeError('Install peft for LoRA/QLoRA') from exc
        if a.mode=='qlora': model=prepare_model_for_kbit_training(model)
        model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules='all-linear',task_type='CAUSAL_LM'))
        model.print_trainable_parameters()
    model.config.use_cache=False
    args=h.TrainingArguments(output_dir=str(root),max_steps=a.steps,per_device_train_batch_size=a.batch,per_device_eval_batch_size=1,gradient_accumulation_steps=a.accumulate,learning_rate=a.lr,optim='adamw_torch',max_grad_norm=1.,lr_scheduler_type='linear',warmup_ratio=.03,logging_steps=1,logging_nan_inf_filter=False,eval_strategy='steps',eval_steps=a.save_every,save_strategy='steps',save_steps=a.save_every,save_total_limit=3,report_to=[],seed=a.seed,data_seed=a.seed,use_cpu=d.type=='cpu',bf16=d.type=='cuda' and torch.cuda.is_bf16_supported(),gradient_checkpointing=a.mode=='qlora',remove_unused_columns=False)
    if args.device.type!=d.type: raise ValueError(f'Trainer selected {args.device}, requested {d}; choose a compatible device')
    class Guard(h.TrainerCallback):
        def on_pre_optimizer_step(self,args,state,control,model=None,**kwargs):
            if model is not None and any(not torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None):
                raise FloatingPointError('Non-finite gradient; optimizer step blocked')
        def on_log(self,args,state,control,logs=None,**kwargs):
            logs=logs or {}
            for key in ('loss','grad_norm','eval_loss'):
                if key in logs and not math.isfinite(logs[key]): raise FloatingPointError(f'Non-finite {key}; resume last saved checkpoint')
            if 'eval_loss' in logs:
                try: ppl=math.exp(logs['eval_loss'])
                except OverflowError: ppl=float('inf')
                print(f'❁ VALIDATION | loss {logs["eval_loss"]:.6f} | perplexity {ppl:.6g}',flush=True)
            if d.type=='cuda':
                print(f'✿ GPU | allocated {torch.cuda.memory_allocated()/2**30:.2f} GiB | reserved {torch.cuda.memory_reserved()/2**30:.2f} GiB | peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB',flush=True)
    class CheckedTrainer(h.Trainer):
        def compute_loss(self,model,inputs,return_outputs=False,**kwargs):
            loss,outputs=super().compute_loss(model,inputs,return_outputs=True,**kwargs)
            if not torch.isfinite(loss).item(): raise FloatingPointError('Non-finite instruction loss; previous checkpoint retained')
            return (loss,outputs) if return_outputs else loss
    trainer=CheckedTrainer(model=model,args=args,train_dataset=tr,eval_dataset=va,data_collator=lambda examples:collate(examples,tok.pad_token_id),processing_class=tok,callbacks=[Guard()])
    if not a.resume: write_json(meta,settings)
    try:
        result=trainer.train(resume_from_checkpoint=a.resume)
    except torch.OutOfMemoryError as exc:
        raise RuntimeError('GPU memory exhausted: reduce --batch or --max-length, select a smaller model, or try LoRA/QLoRA where supported. Resume an existing checkpoint with its original settings.') from exc
    print(f'✿ TRAIN | {result.metrics}',flush=True)
    print(f'❁ HELD-OUT | {trainer.evaluate()}',flush=True)
    final=root/'final'
    trainer.save_model(str(final)); tok.save_pretrained(final)
    write_json(final/'zora_instruction.json',settings)
    print(f'Instruction model: {final}',flush=True)

def open_model(path,device):
    h=hf()
    if not Path(path).is_dir(): raise ValueError('Use an exported instruction model directory, not a raw .pt checkpoint')
    tok=tokenizer_for(h,path)
    if (Path(path)/'adapter_config.json').is_file():
        try: from peft import AutoPeftModelForCausalLM
        except ImportError as exc: raise RuntimeError('Install peft to load an adapter') from exc
        m=AutoPeftModelForCausalLM.from_pretrained(path,trust_remote_code=False)
    else:
        m=h.AutoModelForCausalLM.from_pretrained(path,trust_remote_code=False)
    m.config.use_cache=True
    return tok,m.to(device).eval()

@torch.inference_mode()
def answer(model,tok,r,a,device):
    ids=prompt_ids(tok,r)
    if len(ids)+a.tokens>getattr(model.config,'max_position_embeddings',10**9):
        raise ValueError('Prompt and requested generation exceed model context')
    x=torch.tensor([ids],device=device)
    kw=dict(max_new_tokens=a.tokens,do_sample=a.temperature>0,pad_token_id=tok.pad_token_id,attention_mask=torch.ones_like(x))
    eos=model.generation_config.eos_token_id
    eos=[eos] if isinstance(eos,int) else list(eos or [])
    if tok.eos_token_id not in eos: eos.append(tok.eos_token_id)
    kw['eos_token_id']=eos
    if a.temperature>0: kw.update(temperature=a.temperature,top_p=a.top_p)
    output=model.generate(x,**kw)[0,len(ids):]
    return tok.decode(output,skip_special_tokens=True)

def generate(a):
    if a.tokens<1 or not math.isfinite(a.temperature) or a.temperature<0 or not 0<a.top_p<=1: raise ValueError('Invalid generation settings')
    d=hardware(a.device); tok,m=open_model(a.model,d)
    torch.manual_seed(a.seed)
    lang=LANGUAGES.get(a.language.strip().lower(),a.language.strip().lower())
    print(answer(m,tok,dict(language=lang,question=a.prompt),a,d))

def code_text(text):
    match=re.fullmatch(r'\s*~~~([^\n]*)\n(.*?)\n~~~\s*',text,re.S)
    # Also accept ordinary Markdown fenced code.
    if not match: match=re.fullmatch(r'\s*\x60\x60\x60([^\n]*)\n(.*?)\n\x60\x60\x60\s*',text,re.S)
    return (match.group(2),match.group(1).strip().lower()) if match else (text,'')

def syntax(text,language):
    code,tag=code_text(text)
    tag=LANGUAGES.get(tag,tag)
    if tag and tag!=language: return False
    if language=='python':
        try: ast.parse(code); return True
        except (SyntaxError,ValueError): return False
    if language in ('c#','lua'):
        try:
            from tree_sitter_language_pack import get_parser
            parser=get_parser('csharp' if language=='c#' else 'lua')
            return not parser.parse(code.encode('utf-8')).root_node.has_error
        except Exception: return None
    return None

def exact_answer(actual,expected,language):
    actual,_=code_text(actual); expected,_=code_text(expected)
    if language=='python':
        try: return ast.dump(ast.parse(actual))==ast.dump(ast.parse(expected))
        except (SyntaxError,ValueError): return False
    return actual.strip()==expected.strip()

FIXTURES=[
    dict(language='python',question='Write python code that prints hello',answer='print("hello")'),
    dict(language='python',question='Write Python code that prints the sum of 17 and 26.',answer='print(17 + 26)'),
    dict(language='c#',question='Write a C# statement that prints the number 37.',answer='Console.WriteLine(37);'),
    dict(language='lua',question='Write Lua code that prints the string zebra.',answer='print("zebra")'),
]

def evaluate(a):
    if a.tokens<1: raise ValueError('Invalid generation length')
    d=hardware(a.device); tok,m=open_model(a.model,d)
    a.temperature=0.; a.top_p=1.
    cases=dataset(a.data)['validation'] if a.data else FIXTURES
    results=[]; start=time.monotonic()
    for r in cases:
        generated=answer(m,tok,r,a,d)
        ok=syntax(generated,r['language'])
        match=exact_answer(generated,r['answer'],r['language'])
        results.append(dict(language=r['language'],question=r['question'],generated=generated,expected=r['answer'],exact_or_ast_match=match,syntax_ok=ok,instruction_adherence_reference_proxy=match))
    report=dict(cases=results,exact_or_ast_match=sum(x['exact_or_ast_match'] for x in results)/len(results),syntax_checked=sum(x['syntax_ok'] is not None for x in results),syntax_passed=sum(x['syntax_ok'] is True for x in results),seconds=time.monotonic()-start,notes='No generated code executed. Reference match is a conservative proxy, not semantic correctness. Fixed prompts are unseen only if excluded from training.')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if a.output: write_json(a.output,report)

def register(sub):
    s=sub.add_parser('instruction-prepare'); s.add_argument('source'); s.add_argument('output'); s.add_argument('--validation-fraction',type=float,default=.1); s.add_argument('--seed',type=int,default=42); s.set_defaults(run=prepare)
    s=sub.add_parser('instruction-train'); s.add_argument('--data',required=True); s.add_argument('--model',required=True); s.add_argument('--revision',default='main'); s.add_argument('--output',required=True); s.add_argument('--mode',choices=['full','lora','qlora'],default='lora'); s.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto'); s.add_argument('--resume'); s.add_argument('--lr',type=float,default=.0001)
    for key,default in [('steps',100),('batch',1),('accumulate',8),('max-length',512),('save-every',25),('seed',42)]: s.add_argument('--'+key,type=int,default=default)
    s.set_defaults(run=train)
    for name,run in [('instruction-generate',generate),('instruction-evaluate',evaluate)]:
        s=sub.add_parser(name); s.add_argument('--model',required=True); s.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto'); s.add_argument('--tokens',type=int,default=128); s.add_argument('--seed',type=int,default=42)
        if name=='instruction-generate':
            s.add_argument('--language',required=True); s.add_argument('--prompt',required=True); s.add_argument('--temperature',type=float,default=0.); s.add_argument('--top-p',type=float,default=.9)
        else:
            s.add_argument('--data'); s.add_argument('--output')
        s.set_defaults(run=run)
