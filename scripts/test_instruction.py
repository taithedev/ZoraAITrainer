import importlib.util
import tempfile
import unittest
from pathlib import Path
import torch

spec=importlib.util.spec_from_file_location('instruction',Path(__file__).resolve().parents[1]/'internal/llm/instruction.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class FakeTokenizer:
    eos_token_id=99
    def apply_chat_template(self,messages,tokenize,add_generation_prompt):
        if add_generation_prompt: return [1,2,3]
        return [1,2,3,4,5,99]

class Tests(unittest.TestCase):
    def test_txt(self):
        text='### Language: Python\n### Question\nwrite it\n### Answer\nif True:\n    print("é")\n### Explanation\nok\n### End\n'
        r=list(m.parse_text(text,'test'))[0]
        self.assertEqual(r['answer'],'if True:\n    print("é")')
        self.assertEqual(r['language'],'python')
        with self.assertRaises(ValueError): list(m.parse_text(text.replace('### End',''),'test'))
    def test_split(self):
        a=dict(language='python',question='Print a string',answer='print("a")',explanation='')
        b=dict(a,answer='print("b")')
        c=dict(language='c#',question='Declare a variable',answer='int x = 7;',explanation='')
        d=dict(language='lua',question='Create a table',answer='local t = {}',explanation='')
        tr,va,dups=m.split_examples([a,b,c,d,a],.5,42)
        self.assertEqual(dups,1)
        self.assertEqual(a in tr,b in tr)
        self.assertTrue(tr and va)
        self.assertEqual(len(tr)+len(va),4)
    def test_mask(self):
        tok=FakeTokenizer()
        r=dict(language='python',question='test',answer='x')
        x=m.encode(tok,r,6)
        self.assertEqual(x['labels'],[-100,-100,-100,4,5,99])
        b=m.collate([x,dict(input_ids=[1,2],labels=[-100,2])],99)
        self.assertEqual(b['labels'][1].tolist(),[-100,2,-100,-100,-100,-100])
        self.assertEqual(b['attention_mask'][1].tolist(),[1,1,0,0,0,0])
        with self.assertRaises(ValueError): m.encode(tok,r,5)
    def test_hello_fixture(self):
        r=m.FIXTURES[0]
        self.assertEqual(r['question'],'Write python code that prints hello')
        self.assertTrue(m.syntax("print('hello')",'python'))
        self.assertTrue(m.exact_answer("print('hello')",r['answer'],'python'))
        self.assertFalse(m.exact_answer('Lua Question :',r['answer'],'python'))

if __name__=='__main__': unittest.main()
