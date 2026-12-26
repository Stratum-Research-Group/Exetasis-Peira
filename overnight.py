"""Standalone CPU experiments against the Round 92 Git objects. See overnight.md."""
import argparse, hashlib, json, os, subprocess, sys, time, types
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

REV = "1cdaf3c20de42785fb95e3a39a3c87d93b0a0daa"
p = argparse.ArgumentParser()
p.add_argument("checkout", type=Path)
p.add_argument("--out", type=Path, default=Path("exetasis-overnight"))
p.add_argument("--seeds", type=int, default=1000)
p.add_argument("--hours", type=float, default=8)
args = p.parse_args()
if args.hours <= 0 or args.seeds < 1:
    p.error("positive hours and seeds required")
start = time.monotonic()
for name in ("manifold_v1", "manifold_v2"):
    raw = subprocess.check_output(["git", "-C", str(args.checkout), "show", REV+":"+name+".py"])
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    exec(compile(raw, name+".py", "exec"), vars(mod))
from manifold_v2 import input_dependent_T as T, VersionedProvisionalMemoryV2 as Memory
from manifold_v2 import InterruptibleRangefinderV2 as Learner

def rng(i, task):
    return np.random.default_rng([930000, i, task])

def rows(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def recall(i):
    # 16 overlapping windows, same axis and signal throughout each trajectory.
    g = rng(i, 1)
    d, k, stride = 64, 128, 32
    x = rows(g.normal(size=(k+15*stride,d)))
    u, v, b = np.linalg.qr(g.normal(size=(d,3)))[0].T
    noise = .15 * (np.sqrt(.9/d)*g.normal(size=x.shape) +
                   np.sqrt(.1)*np.outer(g.normal(size=len(x)),u))
    out = {}
    for strength in (0., .15, .30):
        r = noise + strength*np.outer(x@v,u)
        out[str(strength)] = [T(r[t:t+k],x[t:t+k],u) for t in range(0,16*stride,stride)]
    # Rotate signal between two known orthogonal axes, measure both.
    out["angles"] = {}
    for angle in (0,30,60,90):
        a = np.deg2rad(angle)
        r = noise + .30*np.outer(x@v,np.cos(a)*u+np.sin(a)*b)
        out["angles"][str(angle)] = [T(r[:k],x[:k],axis) for axis in (u,b)]
    out["null_two"] = [T(noise[:k],x[:k],axis) for axis in (u,b)]
    return out

def transfer(i):
    # Same two facts, opposite reliability. Feedback arrives on the frequent fact.
    g = rng(i, 2)
    ids = (g.random(600) < .1).astype(int)
    out = {}
    for policy in ("shared","local","fixed"):
        stores = [Memory(np.zeros((2,8))) for _ in range(2)]
        err = [[],[]]
        for t, fid in enumerate(ids.tolist()):
            s = stores[fid if policy=="local" else 0]
            proposal = np.ones(8)/np.sqrt(8)
            s.stage(fid,t,proposal)
            pred,cands = s.read(fid)
            truth = proposal if fid==0 else np.zeros(8)
            err[fid].append(float(np.sum((pred-truth)**2)))
            if policy != "fixed":
                s.resolve_versioned(fid,t,False,proposal,cands,truth,commit_write=False)
        out[policy] = [float(np.mean(e)) if e else None for e in err]
    return out

def learner(i):
    g = rng(i,3)
    d = 64
    x = rows(g.normal(size=(384,d)))
    a,b = [np.linalg.qr(g.normal(size=(d,8)))[0] for _ in range(2)]
    y = (x@a)@b.T
    y[192:] *= -1
    out = {}
    for scale in (.5,1.,2.):
        model = Learner(d=d,r=8)
        errors = []
        with np.errstate(over="ignore",invalid="ignore"):
            for xx,yy in zip(x,y):
                _,e = model.step(scale*xx,scale*yy)
                errors.append(e/scale)
                if not np.isfinite(e):
                    break
        out[str(scale)] = dict(finite=bool(np.isfinite(errors).all()),
            peak=float(max(errors)) if np.isfinite(errors).all() else None,
            late=float(np.mean(errors[-64:])) if np.isfinite(errors).all() else None,
            fits=model.fits, replacements=model.replacements)
    return out

def ledger():
    s = Memory(np.zeros((4,8)))
    out = []
    for t in range(100000):
        s.resolve_versioned(t%4,t,False,np.ones(8))
        if t+1 in (1000,10000,100000):
            blob = json.dumps(s.save_state(),separators=(",",":")).encode()
            clone = Memory.load_state(json.loads(blob))
            out.append([t+1,len(blob),len(s.seen_commit_ids),
                        clone.resolve_versioned(0,0,True,np.ones(8))])
    return out

def guard():
    g = rng(0,4)
    x = rows(g.normal(size=(128,64)))
    u = np.eye(64)[0]
    r = np.outer(x[:,0],u)
    return {str(c):T(c*r,x,u) for c in (1.,1e-4,1e-6,1e-7,0.)}

def write(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2),encoding="utf-8")
    os.replace(tmp,path)

out = args.out
out.mkdir(parents=True,exist_ok=True)
meta = dict(commit=REV, script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            numpy=np.__version__, python=sys.version)
if (out/"meta.json").exists() and json.loads((out/"meta.json").read_text()) != meta:
    raise SystemExit("Environment or script changed. Use a fresh --out folder.")
write(out/"meta.json",meta)
if not (out/"fixed.json").exists():
    write(out/"fixed.json",dict(guard=guard(),ledger=ledger()))
# Calibration streams are disjoint from all evaluation seeds.
if not (out/"thresholds.json").exists():
    cal = [recall(i) for i in range(600)]
    write(out/"thresholds.json",dict(single=float(np.quantile([z["0.0"][0] for z in cal],.975)),
        maximum=float(np.quantile([max(z["null_two"]) for z in cal],.975))))
thr = json.loads((out/"thresholds.json").read_text())
results = []
for i in range(1000,1000+args.seeds):
    path = out/f"seed_{i}.json"
    if not path.exists():
        if time.monotonic()-start >= args.hours*3600:
            break
        write(path,dict(seed=i,recall=recall(i),transfer=transfer(i),learner=learner(i)))
    results.append(json.loads(path.read_text()))
    if len(results)%25==0:
        print(len(results),"seeds complete",flush=True)
if not results:
    raise SystemExit("No evaluation seeds yet. Resume with the same output folder.")
summary = dict(n=len(results),thresholds=thr,elapsed_s=time.monotonic()-start)
for key in ("0.0","0.15","0.3"):
    ok = np.array([z["recall"][key] for z in results]) < thr["single"]
    summary["accept_"+key] = dict(first=float(ok[:,0].mean()),any16=float(ok.any(1).mean()),
                                  reject_any16=float((~ok).any(1).mean()))
for a in ("null_two","0","30","60","90"):
    pair = np.array([z["recall"]["null_two"] if a=="null_two" else z["recall"]["angles"][a] for z in results])
    summary["axes_"+a] = dict(one=float((pair[:,0]<thr["single"]).mean()),
                              two=float((pair.max(1)<thr["maximum"]).mean()))
for key in ("shared","local","fixed"):
    summary[key+"_common_rare"] = [float(np.mean([z["transfer"][key][j] for z in results
        if z["transfer"][key][j] is not None])) for j in (0,1)]
for key in ("0.5","1.0","2.0"):
    cells = [z["learner"][key] for z in results]
    good = [c for c in cells if c["finite"]]
    summary["scale_"+key] = dict(failures=len(cells)-len(good),
        median_peak=float(np.median([c["peak"] for c in good])) if good else None,
        median_late=float(np.median([c["late"] for c in good])) if good else None)
write(out/"summary.json",summary)
print(json.dumps(summary,indent=2))
