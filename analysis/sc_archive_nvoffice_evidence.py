"""Research-only metadata and analysis timestamp extraction, read-only on source."""
import os,re,csv,subprocess,collections,json
from pathlib import Path
home=Path.home()
out=Path(r"\\192.168.0.197\G\research_archive_evidence_20261205\nvoffice_live")
out.mkdir(parents=True,exist_ok=True)
pat=re.compile(r'20(?:23|24|25|26)[_-]\d{2}[_-]\d{2}[-_T ]\d{2}[_:-]\d{2}[_:-]\d{2}')
research=re.compile(r'rqs|spin|echo|deer|scc|charge|rabi|resonance|odmr|ramsey|correlation|tomography|calibrat|johnson|qnami|figure|bloch|cornell|nuclear|nv[_ -]|contrast|slm|dmd',re.I)
refs=set(); artifacts=[]; errors=[]; stats=[]
def record(kind,p,txt,detail=""):
    for m in pat.finditer(txt):refs.add(("".join(c for c in m.group() if c.isdigit()),"NVOffice_live",kind,str(p),detail))
def scan(p,kind,artifact=False):
    try:
        s=p.stat(); record(kind,p,p.name)
        if artifact:artifacts.append(("NVOffice_live",str(p),s.st_size,kind))
        if p.suffix.lower() in (".py",".ipynb",".md",".json",".txt",".m",".tex",".csv") and s.st_size<=4_000_000:
            for i,line in enumerate(p.read_text(encoding="utf-8",errors="ignore").splitlines(),1):
                if pat.search(line):record(kind,p,line,str(i))
    except OSError as e:errors.append((str(p),str(e)))
for p in (home/"Downloads").iterdir():
    if p.is_file() and p.suffix.lower() in (".png",".jpg",".jpeg",".svg",".pdf",".py",".ipynb",".npz",".csv",".txt",".zip",".pptx") and (research.search(p.name) or pat.search(p.name)):scan(p,"download",True)
for repo in (home/"GitHub"/"dioptric",home/"Documents"/"GitHub"/"dioptric"):
    if not repo.is_dir():continue
    n=0; before=len(refs)
    scopes=[s for s in ("analysis","figures","scrapcode","tomography_reanalysis","model_select_out","shared_49G_traces","data_manager","RQS_toolkit") if (repo/s).is_dir()]
    for scope in scopes:
        for root,dirs,files in os.walk(repo/scope):
            dirs[:]=[x for x in dirs if x not in ("__pycache__",".git",".ipynb_checkpoints","node_modules",".venv","venv")]
            for name in files:
                p=Path(root)/name
                if p.suffix.lower() not in (".py",".ipynb",".md",".json",".txt",".m",".tex",".csv",".png",".pdf",".svg",".npz",".npy",".pptx",".zip",".jpg"):continue
                kind="local_cache" if scope=="data_manager" else "working_tree"
                scan(p,kind,True);n+=1
    print("TREE",repo,n,len(refs)-before,flush=True)
    cmd=["git","-c","safe.directory="+str(repo).replace("\\","/"),"-C",str(repo),"log","--all","--since=2023-11-01","--no-ext-diff","--no-textconv","--format=COMMIT:%h","-p","--","analysis/*.py","analysis/**/*.py","scrapcode/*.py","scrapcode/**/*.py"]
    hist=0
    try:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,encoding="utf-8",errors="replace")
        commit=""; path=""
        for line in proc.stdout:
            if line.startswith("COMMIT:"):commit=line.strip()[7:]
            elif line.startswith(("+++ b/","--- a/")):path=line.strip()[6:]
            elif line.startswith(("+","-")) and not line.startswith(("+++","---")) and pat.search(line):
                record("git_patch",repo/path,line,commit);hist+=1
        proc.wait()
        if proc.returncode:errors.append((str(repo),"git exit "+str(proc.returncode)))
    except OSError as e:errors.append((str(repo),str(e)))
    stats.append(("NVOffice_live",str(repo),n,len(refs)-before,hist))
    print("HISTORY",repo,hist,flush=True)
for filename,header,data in [("references.csv",["timestamp","origin","kind","path","line_or_commit"],sorted(refs)),("artifacts.csv",["origin","path","bytes","kind"],artifacts),("scans.csv",["origin","repo","files","references","git_lines"],stats),("errors.csv",["path","error"],errors)]:
    with (out/filename).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f);w.writerow(header);w.writerows(data)
print("COMPLETE",len(refs),"references",len(artifacts),"artifacts",len(errors),"errors",flush=True)
