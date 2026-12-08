"""Resolve repeated observation subsets using only the seeded manifest and camera IDs."""
import json
import random
from pathlib import Path

def ensure_distinct(case):
    rng=random.Random('42/distinct/'+case['key'])
    changed=[]
    for cfg in range(4):
        used=set()
        for r in range(3):
            n=f'C{cfg}r{r}'
            obs=case['C'][n]
            def key(x):return tuple(sorted(map(tuple,x)))
            if key(obs) in used:
                if cfg==0:
                    pool=[v for v in case['singles'].values() if key(v) not in used]
                    obs=rng.choice(pool)
                else:
                    # Preserve the exact six diverse camera directions and poses. Rotate
                    # their associations to obtain a distinct calibrated observation set.
                    cams=[c for _,c in obs]
                    for shift in range(1,len(cams)):
                        option=[[t,cams[(i+shift)%len(cams)]] for i,(t,_) in enumerate(obs)]
                        if key(option) not in used:
                            obs=option
                            break
                assert key(obs) not in used
                case['C'][n]=obs
                changed.append(n)
            used.add(key(obs))
    return changed
