"""Precision, provenance and replay witnesses for the fixed local diagnostic."""
import hashlib
import json
from pathlib import Path
import sys
import weakref
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from experiments.derivative_resolution import close


class PrecisionTrace(TorchDispatchMode):
    def __init__(self,seeds):
        super().__init__();self.tags={};self.ops=[];self.violations=[]
        for value in seeds:
            if isinstance(value,torch.Tensor):self.tags[id(value)]=weakref.ref(value)

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};leaves,_=tree_flatten((args,kwargs))
        dependent=any(isinstance(v,torch.Tensor) and id(v) in self.tags and self.tags[id(v)]() is v for v in leaves)
        result=func(*args,**kwargs)
        if dependent:
            values,_=tree_flatten(result);dtypes=[]
            for value in values:
                if isinstance(value,torch.Tensor):
                    self.tags[id(value)]=weakref.ref(value)
                    if value.is_floating_point():
                        dtypes.append(str(value.dtype))
                        if value.dtype!=torch.float64:self.violations.append(dict(operator=str(func),dtype=str(value.dtype)))
            self.ops.append(dict(operator=str(func),dtypes=dtypes))
        return result

    def report(self):
        return dict(valid=bool(self.ops) and not self.violations,dependent_operators=len(self.ops),operator_sha256=hashlib.sha256(json.dumps(self.ops,sort_keys=True).encode()).hexdigest(),violations=self.violations)


def imported_sources(root,identity,upstream,entry):
    from experiments.learning_protocol import verify_upstream_modules
    import diffdrr
    root=Path(root).resolve();main=Path(sys.modules['__main__'].__file__).resolve()
    if main!=root/entry:raise ValueError('Executed entry point differs')
    receipt={}
    for name,module in tuple(sys.modules.items()):
        file=getattr(module,'__file__',None)
        if not file:continue
        path=Path(file).resolve()
        if name=='__main__' or name.startswith(('experiments.','src.fvr')):
            if not path.is_relative_to(root):raise ValueError('Project import outside declared root')
            relative=path.relative_to(root).as_posix();digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if digest!=identity['files'].get(relative):raise ValueError('Imported source differs')
            receipt[name]=dict(path=relative,sha256=digest)
    verify_upstream_modules(upstream)
    package=Path(diffdrr.__file__).resolve().parent
    for name,module in tuple(sys.modules.items()):
        if name=='diffdrr' or name.startswith('diffdrr.'):
            path=Path(module.__file__).resolve()
            if not path.is_relative_to(package):raise ValueError('DiffDRR module origin differs')
    return dict(project=receipt,diffdrr_root=str(package),diffdrr_files={p.relative_to(package).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(package.rglob('*.py'))})


def replay(row,case,reference):
    expected=reference[case['id']]
    bound=row.get('case_receipt')=={k:case[k] for k in ('base_matrix','truth_matrix','sigma','contrast','target_sha256')}
    raw=row['derivatives'];old=expected['derivatives'];scale=max(1.,abs(old['loss']))
    matched=bound and row['assessment']['state']==expected['state'] and abs(raw['loss']-old['loss'])<=max(1e-10,1e-8*scale) and close(raw['gradient'],old['gradient'])
    return dict(matched=bool(matched),case_bound=bound,state_matches=row['assessment']['state']==expected['state'],loss_delta=raw['loss']-old['loss'],gradient_close=close(raw['gradient'],old['gradient']))


def recover(cases,output,arms):
    from experiments.derivative_resolution_execution import journal_rows
    rows=[]
    for case in cases:
        journal=journal_rows(Path(output)/case['dataset'])
        for arm in arms:
            found=[r for r in journal if r.get('case_id')==case['id'] and r.get('arm')==arm]
            rows.append(dict(found[0],worker_accepted=False) if len(found)==1 else dict(case_id=case['id'],arm=arm,status='not_returned' if not found else 'invalid_evidence',worker_accepted=False))
    return rows
