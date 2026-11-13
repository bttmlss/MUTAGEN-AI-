import sys, os, random, importlib.util
sys.path.insert(0,'.')
import numpy as np
import run_net_engine as NEnew
spec=importlib.util.spec_from_file_location("NEold","run_net_engine.py.before-sgopt",loader=importlib.machinery.SourceFileLoader("NEold","run_net_engine.py.before-sgopt"))
import importlib.machinery
old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
from run_design_b import build_probes
from mutation import SEED_M0
from moves import VOCAB, MACROS
probes=build_probes(); bl=NEnew.build_bloated(probes)
rng=random.Random(5); toks=list(VOCAB)+list(MACROS.keys())
seqs=[tuple(SEED_M0)]
for _ in range(200):
    L=rng.randint(1,12); seqs.append(tuple(rng.choice(toks) for _ in range(L)))
bad=0
for s in seqs:
    a=old.shared_grid(s,probes,bl); b=NEnew.shared_grid(s,probes,bl)
    if not np.array_equal(a,b): bad+=1
print("sequences compared:",len(seqs),"mismatches:",bad)
