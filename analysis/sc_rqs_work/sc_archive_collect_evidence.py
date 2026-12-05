"""Extract timestamp references from research analysis sources, not private files."""
import os, re, csv, sys, subprocess, collections, json
from pathlib import Path
mode=sys.argv[1]; out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
home=Path.home(); pat=re.compile(r'20(?:23|24|25|26)[_-]\d{2}[_-]\d{2}[-_T ]\d{2}[_:-]\d{2}[_:-]\d{2}')
def norm(x):return ''.join(c for c in x if c.isdigit())
research=re.compile(r'rqs|spin|echo|deer|scc|charge|rabi|resonance|odmr|ramsey|correlation|tomography|calibrat|johnson|qnami|figure|bloch|cornell|nuclear|nv[_ -]|contrast|slm|dmd',re.I)
repos=["dioptric","dioptric_analysis","chand-lab-dioptric","spin-echo-ai","nv-c13-tomography-qml","nv-center-network-analysis"]
bases=[(mode,home)]
if mode=="SLM":
    bases += [("NVOffice_backup",Path(r"F:\Berkeley Notes\nv_office_backup\chand")),("Purcell_backup",Path(r"F:\Berkeley Notes\purcell_backup\all_users"))]
rows=set(); artifacts=[]; stats=[]; errors=[]
def record(origin,kind,path,txt,detail=""):
    for m in pat.finditer(txt):rows.add((norm(m.group()),origin,kind,str(path),detail))
def scanfile(origin,p,kind):
    record(origin,kind,p,p.name)
    if p.suffix.lower() in (".py",".ipynb",".md",".json",".txt",".m",".jl",".tex",".csv") and p.stat().st_size<=4_000_000:
        try:
            content=p.read_text(encoding="utf-8",errors="ignore")
            for i,line in enumerate(content.splitlines(),1):
                if pat.search(line):record(origin,kind,p,line,str(i))
        except OSError as e:errors.append((str(p),str(e)))
for origin,base in bases:
    print("SOURCE",origin,str(base),flush=True)
    dl=base/"Downloads"
    if dl.is_dir():
        for p in dl.iterdir():
            if p.is_file() and p.suffix.lower() in (".png",".jpg",".jpeg",".svg",".pdf",".py",".ipynb",".npz",".csv",".txt",".zip") and (research.search(p.name) or pat.search(p.name)):
                artifacts.append((origin,str(p),p.stat().st_size,"download_research_candidate"))
                scanfile(origin,p,"download")
    github=base/"GitHub"
    for name in repos:
        repo=github/name
        if not repo.is_dir():continue
        scopes=[x for x in ("analysis","scripts","notebooks","figures","docs","scrapcode") if (repo/x).is_dir()]
        n=0; before=len(rows)
        for scope in scopes:
            for root,dirs,files in os.walk(repo/scope):
                dirs[:]=[x for x in dirs if x not in ("__pycache__",".git",".ipynb_checkpoints","node_modules",".venv","venv")]
                for f in files:
                    p=Path(root)/f
                    if p.suffix.lower() not in (".py",".ipynb",".md",".json",".txt",".m",".jl",".tex",".csv",".png",".pdf",".svg",".npz"):continue
                    try:scanfile(origin,p,"working_tree");n+=1
                    except OSError as e:errors.append((str(p),str(e)))
        print("TREE",origin,name,n,"references",len(rows)-before,flush=True)
        # Historical patches limited to analysis code, not other user files.
        hist=0
        if scopes and (repo/".git").exists() and origin!="Purcell_backup":
            cmd=["git","-c","safe.directory="+str(repo).replace("\\","/"),"-C",str(repo),"log","--all","--since=2023-11-01","--no-ext-diff","--no-textconv","--format=COMMIT:%h","-p","--"]+[s+"/**/*.py" for s in scopes]+[s+"/*.py" for s in scopes]
            try:
                proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,encoding="utf-8",errors="replace")
                commit=""; path=""
                for line in proc.stdout:
                    if line.startswith("COMMIT:"):commit=line.strip()[7:]
                    elif line.startswith("+++ b/"):path=line.strip()[6:]
                    elif line.startswith(("+","-")) and not line.startswith(("+++","---")) and pat.search(line):
                        record(origin,"git_patch",repo/path,line,commit);hist+=1
                proc.wait()
                if proc.returncode: errors.append((str(repo),"git exit "+str(proc.returncode)))
            except OSError as e:errors.append((str(repo),str(e)))
        stats.append((origin,str(repo),n,len(rows)-before,hist))
        print("HISTORY",origin,name,hist,flush=True)
for filename,header,data in [("references.csv",["timestamp","origin","kind","path","line_or_commit"],sorted(rows)),("artifacts.csv",["origin","path","bytes","kind"],artifacts),("scans.csv",["origin","repo","files","references","git_lines"],stats),("errors.csv",["path","error"],errors)]:
    with (out/filename).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(data)
print("COMPLETE",len(rows),"references",len(artifacts),"downloads",len(errors),"errors",str(out),flush=True)
