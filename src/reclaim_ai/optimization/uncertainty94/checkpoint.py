"""Atomic bank and stage receipts. A completed unit is the restart boundary."""
from time import perf_counter as clock
from collections import defaultdict
import numpy as np
from ..search93.campaign import write, pack
from .registry import guard, require, digest, read, fingerprint, CFG, PIN
from .simulation import Bank


class Store:
    def __init__(self,review,out,resume=False,replay=False):
        guard(review)
        self.review,self.out = review,out
        self.times = defaultdict(float)
        self.resume,self.replay = resume,replay
        require(replay or not (out/'artifact_fingerprints.json').exists(),'Sealed output')

    def _path(self,name):
        require(name.replace('_','').isalnum(),'Invalid checkpoint name')
        return self.out/'checkpoints'/(name+'.json')

    def _load(self,name,signature):
        guard(self.review)
        path = self._path(name)
        if not path.exists():
            require(not self.replay,'Missing checkpoint '+name)
            return
        require(self.resume or self.replay,'Existing checkpoint. Use --resume or new directory')
        start = clock()
        item = read(path)
        require(item.pop('checksum')==fingerprint(item) and item['complete'] and
                item['source']==self.review.source and item['signature']==signature and
                item['configuration']==CFG and item['historical']==PIN,'Stale or corrupt receipt '+name)
        if item['archive']:
            require(digest(self.out/item['archive'])==item['sha256'],'Numerical archive mismatch '+name)
        self.times['replay'] += clock()-start
        print('Verified checkpoint',name,flush=True)
        return item

    def _save(self,name,sig,result,seconds,arrays,folder):
        start = clock()
        archive = (folder+'/'+name+'.npz') if arrays else None
        if archive:
            pack(self.out/archive,arrays)
        receipt = dict(complete=True,source=self.review.source,configuration=CFG,historical=PIN,
            signature=sig,seconds=seconds,result=result,archive=archive,
            sha256=digest(self.out/archive) if archive else None)
        write(self._path(name),dict(receipt,checksum=fingerprint(receipt)))
        self.times['serialization'] += clock()-start
        print('Saved',name,'seconds',round(seconds,4),flush=True)
        return receipt

    def bank(self,name,n,seed,role,mass=1000,disabled=False):
        sig = dict(n=n,seed=seed,role=role,mass=mass,disabled=disabled)
        item = self._load(name,sig)
        if item:
            with np.load(self.out/item['archive'],allow_pickle=False) as z:
                b = Bank(self.review,**sig,_saved=z['draws'])
            require(b.meta==item['result']['meta'],'Scenario identity changed')
            return b
        start = clock()
        b = Bank(self.review,**sig)
        self._save(name,sig,dict(meta=b.meta,generation=b.generated,preprocess=b.preprocessed,
            draws_per_second=n/b.generated),clock()-start,dict(draws=b.raw),'scenarios')
        return b

    def stage(self,name,inputs,compute):
        sig = fingerprint(inputs)
        item = self._load(name,sig)
        if not item:
            print('Starting',name,flush=True)
            start = clock()
            result,arrays = compute()
            item = self._save(name,sig,result,clock()-start,arrays,'summaries')
        return item['result']

