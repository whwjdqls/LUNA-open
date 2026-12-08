import concurrent.futures,hashlib,json,os,subprocess,sys,time
from PIL import Image
from gallery import EXE,ROOT
def one(key):
    base=ROOT/'matched_foreground' if os.getenv('BENCH_INPUT_MODE')=='matched' else ROOT
    p=base/'gallery'/key.replace('/','-');neu=key.startswith('neu/')
    files=['inputs.jpg','posed.jpg']+([] if neu else ['canonical.mp4','posed.mp4'])
    while not all((p/f).is_file() for f in files):time.sleep(3)
    for attempt in range(60):
        try:
            for f in files:
                if f.endswith('.mp4'):
                    data=subprocess.run([str(EXE),'-v','error','-threads','1','-i',str(p/f),'-an','-threads','1','-f','framemd5','-'],capture_output=True,text=True,check=True)
                    assert len([a for a in data.stdout.splitlines() if a and not a.startswith('#')])==48
                else:
                    with Image.open(p/f) as im:im.verify()
            (p/'ready').write_text(json.dumps({f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in files}));print('Checked',key,flush=True);return
        except (OSError,AssertionError,subprocess.CalledProcessError):time.sleep(2)
    raise RuntimeError(key)
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(one,sys.argv[1:]))
