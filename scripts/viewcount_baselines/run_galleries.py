"""Create each gallery as soon as its last model finishes."""
import concurrent.futures,sys,time
from gallery import ROOT,compose
def one(key):
    for method in ('lhm','lhmpp'):
        while not (ROOT/method/key/'n6/done.json').is_file():time.sleep(4)
    compose(key);print('Verified gallery',key,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(one,sys.argv[1:]))
