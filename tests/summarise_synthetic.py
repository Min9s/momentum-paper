import glob, json, numpy as np
rows=[json.loads(l) for f in glob.glob('results/synthetic/*.jsonl') for l in open(f)]
for k in ("size","direction","none"):
    R=[r for r in rows if r['kind']==k]
    for st in ("har","range"):
        for c in ("size","direction","flip"):
            x=np.array([r[f'{st}_{c}'] for r in R]); print(f"{k:9} {st:5} {c:9} n={len(R)} mean {x[:,0].mean():7.3f}  L>0 in {int((x[:,1]>0).sum()):2}  U<0 in {int((x[:,2]<0).sum()):2}")
        b=np.array([r[st+'_b'] for r in R]).mean(0); print("   mean coefficients q, z, mean:",b.round(4), " oracle direction",round(np.mean([r['oracle_direction'] for r in R]),3))
