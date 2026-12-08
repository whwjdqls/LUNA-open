import os

def input_paths(root,key):
    prep=root/'prep'/key
    masked=root/'matched_foreground'/'prep'/key/'body'
    if os.getenv('BENCH_INPUT_MODE')=='matched':
        return root/'matched_foreground',prep,True,[(m,masked) for m in ('ARG','LHM','LHM++')]
    arg=masked if key.startswith('neu/') else prep/'ref'
    return root,prep,False,[('ARG',arg),('LHM',prep/'lhm'),('LHM++',prep/'lhmpp')]
