"""Build each synchronized comparison after all nine reconstructions are available."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
from gallery import ROOT, compose
def build(key):
    root=ROOT/'matched_foreground'
    paths=[root/m/key/'n6'/'done.json' for m in ('lhm','lhmpp')]
    if not key.startswith('neu/'):
        paths.append(root/'arg/orbit-qa'/(key.replace('/','-')+'-n06.json'))
    while not all(f.exists() for f in paths):time.sleep(3)
    compose(key);print('Completed',key,flush=True)
if __name__=='__main__':
    os.environ['BENCH_INPUT_MODE']='matched'
    with ThreadPoolExecutor(max_workers=3) as workers:list(workers.map(build,sys.argv[1:]))
