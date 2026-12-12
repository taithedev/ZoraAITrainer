"""Offline tiny model test. Exact hello is deliberately in training; unseen fixtures are reported only."""
import importlib.util
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast

spec=importlib.util.spec_from_file_location('instruction',Path(__file__).resolve().parents[1]/'internal/llm/instruction.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
torch.set_num_threads(2)
torch.manual_seed(42)
with tempfile.TemporaryDirectory() as d:
    root=Path(d); base=root/'base'; base.mkdir()
    cases=m.FIXTURES
    words=['<unk>','<pad>','<eos>','<user>','<assistant>','Language:']
    for r in cases: words.extend((r['language']+' '+r['question']+' '+r['answer']).split())
    vocab={w:i for i,w in enumerate(dict.fromkeys(words))}
    tokenizer=Tokenizer(WordLevel(vocab,unk_token='<unk>')); tokenizer.pre_tokenizer=WhitespaceSplit()
    tok=PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token='<unk>',pad_token='<pad>',eos_token='<eos>',additional_special_tokens=['<user>','<assistant>'])
    tok.chat_template="{% for message in messages %}{{ '<user> ' if message['role']=='user' else '<assistant> ' }}{{ message['content'] + ' <eos> ' }}{% endfor %}{% if add_generation_prompt %}{{ '<assistant> ' }}{% endif %}"
    tok.save_pretrained(base)
    GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab),n_positions=64,n_embd=32,n_layer=1,n_head=2,eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,bos_token_id=tok.eos_token_id)).save_pretrained(base)
    data=root/'instructions.json'; m.write_json(data,dict(format='zora-instruction-v1',train=[cases[0]],validation=cases[1:]))
    output=root/'run'
    args=SimpleNamespace(data=str(data),model=str(base),revision='main',output=str(output),mode='full',device='cpu',resume=None,lr=.001,steps=100,batch=1,accumulate=1,max_length=48,save_every=50,seed=42)
    m.train(args)
    state=json.loads((output/'checkpoint-100'/'trainer_state.json').read_text())
    losses=[x['loss'] for x in state['log_history'] if 'loss' in x]
    assert losses[-1]<losses[0]*.6,(losses[0],losses[-1])
    print(f'Offline tiny instruction training loss: {losses[0]} -> {losses[-1]}')
    tok,model=m.open_model(output/'final',torch.device('cpu'))
    generation=SimpleNamespace(tokens=8,temperature=0.,top_p=1.)
    actual=m.answer(model,tok,cases[0],generation,torch.device('cpu'))
    assert m.exact_answer(actual,cases[0]['answer'],'python'),repr(actual)
    print('Seen hello overfit smoke passed:',repr(actual))
    for case in cases[1:]:
        actual=m.answer(model,tok,case,generation,torch.device('cpu'))
        print('UNSEEN',case['language'],repr(actual),'match',m.exact_answer(actual,case['answer'],case['language']))
    print('Unseen output is reported, not a quality guarantee.')
