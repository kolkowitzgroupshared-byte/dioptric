"""Separate acquisition storage from derived analysis. No hardware access."""
from pathlib import Path
import datetime, hashlib, json, re, subprocess, socket, os
ANALYSIS_BRANCH = "branch_sc_analysis"
# Verified legacy method -> acquisition family. Explicit source paths supersede guesses.
def analysis_category(source_file):
    n=Path(source_file).stem.lower()
    p={x.lower() for x in Path(source_file).parts}
    if 'spin_echo_work' in p or 'spin_echo' in n or n in ('plots','echo_plot_helpers'):return 'spin_echo'
    if 'rqs_c13_bath' in n:return 'rqs_c13_bath'
    if 'rqs_c13_random_x' in n:return 'rqs_c13_random_x'
    if 'rqs_c13_correlation' in n:return 'rqs_c13_correlation'
    if 'rqs_multisine' in n:return 'rqs_multisine'
    if 'rqs_c13' in n or 'c13_rqs' in n:return 'rqs_c13'
    if 'rqs' in n or 'sc_rqs_work' in p:return 'rqs_multimask_correlation'
    if 'arbitrary_gate_z_only' in n or 'cornell_z_only' in n:return 'arbitrary_gate_z_only'
    if 'arbitrary_gate' in n:return 'arbitrary_gate_tomography'
    if 'resonance' in n or 'esr_' in n or 'odmr' in n:return 'resonance'
    if 'iq_delay' in n:return 'calibrate_iq_delay'
    if 'rabi_iq_amplitude' in n:return 'rabi_iq_amplitude'
    if 'rabi_iq_phase' in n:return 'rabi_iq_phase'
    if 'deer_hahn_p1' in n:return 'deer_hahn_p1_pulse_position_scan'
    if 'deer_hahn_rabi' in n:return 'deer_hahn_rabi'
    if 'deer_hahn' in n or 'p1_deer' in n:return 'deer_hahn'
    if 'rabi' in n:return 'rabi'
    if 'ramsey' in n:return 'ramsey'
    if 'optimize_amp_duration_charge' in n:return 'optimize_amp_duration_charge_state_histograms'
    if 'optimize_charge_state_histogram' in n:return 'optimize_charge_state_histograms'
    if 'optimize_scc_amp_duration' in n:return 'optimize_scc_amp_duration'
    if 'optimize_scc' in n:return 'optimize_scc'
    if 'scc_snr' in n:return 'scc_snr_check'
    if 'particle_memory' in n:return 'charge_state_particle_memory'
    if 'charge_state_histograms' in n:return 'charge_state_histograms'
    if 'simple_correlation' in n:return 'simple_correlation_test'
    if 'relaxation_interleave' in n:return 'relaxation_interleave'
    if 'xy_nv' in n:return 'xy'
    return '_unclassified'
def is_analysis_script(source_file,repo_root):
    p=Path(source_file)
    # Do not classify by sc_ prefix. Explicit acquisition paths always win.
    if any(x.lower() in ('majorroutines','controlpanels','servers','slmsuite') for x in p.parts):return False
    if 'analysis' in {x.lower() for x in p.parts}:return True
    # Existing callers sometimes pass only a script basename.
    if len(p.parts)==1:
        repo=Path(repo_root)
        if any(next((repo/folder).rglob(p.name),None) is not None for folder in ('majorroutines','controlpanels','servers','slmsuite')):return False
        return next((repo/'analysis').rglob(p.name),None) is not None
    return False
def legacy_analysis_folder(root,pc,source_file,month,subfolder=None):
    p=Path(root)/f'pc_{pc}'/ANALYSIS_BRANCH/analysis_category(source_file)/Path(source_file).stem/month
    return p/subfolder if subfolder else p
def _safe_component(value):
    s=str(value)
    if not s or s in ('.','..') or any(c in s for c in '\\/:*?"<>|') or s.endswith((' ','.')):raise ValueError(f'Invalid path component: {s!r}')
    return s
def _storage_root(root,sources):
    root=Path(root)
    if root.is_dir():return root
    for p in sources:
        parts=p.parts
        for i,part in enumerate(parts):
            if part.lower()=="nvdata" and i+1<len(parts) and parts[i+1].lower().startswith("pc_"):
                candidate=Path(*parts[:i+1])
                if candidate.is_dir():return candidate
    return root

def resolve_relocated_path(root,path):
    """Resolve historical analysis paths from the migration map; never rewrite acquisition paths."""
    path=Path(path)
    if path.exists():return path
    root=_storage_root(root,[path])
    parts=path.parts
    ix=next((i for i,x in enumerate(parts) if x.lower().startswith("pc_") and i+1<len(parts) and parts[i+1].lower().startswith("branch_")),None)
    if ix is None:return path
    rel=Path(*parts[ix:]).as_posix()
    direct=root/rel
    if direct.exists():return direct
    maps=[]
    for m in (root/"pc_Purcell"/ANALYSIS_BRANCH/"_migration").glob("*/relocation_map.json"):
        try:maps.extend(json.loads(m.read_text(encoding="utf8")))
        except (OSError,ValueError):continue
    for item in sorted(maps,key=lambda x:-len(x["old"])):
        old=item["old"]
        if rel.lower()==old.lower() or rel.lower().startswith(old.lower()+"/"):
            candidate=root/(item["new"]+rel[len(old):])
            if candidate.exists():return candidate
    return path


def analysis_output_folder(root,source_data,analysis_name,version=None,*,dataset_id=None,parameters=None,repo_root=None,create=True,hash_sources=False):
    """Source-aware canonical path. Accept one or multiple actual acquisition paths.
    Multi-acquisition jobs must share PC, acquisition script and acquisition month.
    For RQS partitions pass the parent group_id as dataset_id; no guessing of identities.
    A unique version is created by default, with provenance. Never overwrite a prior run.
    """
    sources=[Path(source_data)] if isinstance(source_data,(str,os.PathLike)) else [Path(p) for p in source_data]
    root=_storage_root(root,sources)
    if not sources:raise ValueError('At least one source acquisition is required')
    ids=[]
    for p in sources:
        parts=p.parts
        try:i=next(i for i,x in enumerate(parts) if x.lower().startswith('pc_') and i+3<len(parts) and parts[i+1].lower().startswith('branch_'))
        except StopIteration:raise ValueError(f'Not an nvdata acquisition path: {p}')
        pc,branch,experiment,month=parts[i:i+4]
        if branch.lower()==ANALYSIS_BRANCH or not re.fullmatch(r'\d{4}_\d{2}',month):raise ValueError(f'Expected acquisition path with YYYY_MM: {p}')
        ids.append((pc,experiment,month))
    if len(set(ids))!=1:raise ValueError('Cross-PC/experiment/month analyses need an explicit grouping policy')
    pc,exp,month=ids[0]
    if dataset_id is None:
        dataset_id=sources[0].stem if len(sources)==1 else 'multi_'+hashlib.sha256('\n'.join(sorted(str(p) for p in sources)).encode()).hexdigest()[:12]
    version=version or datetime.datetime.now().strftime('%Y_%m_%d-%H_%M_%S_%f')
    folder=Path(root)/pc/ANALYSIS_BRANCH/exp/month/_safe_component(dataset_id)/_safe_component(analysis_name)/_safe_component(version)
    if create:
        records=[]
        for p in sources:
            # Resolve supplied mapped path relative to configured root when necessary.
            i=next(i for i,x in enumerate(p.parts) if x.lower()==pc.lower())
            actual=Path(root).joinpath(*p.parts[i:])
            st=actual.stat()
            rec={'original_path':str(p),'relative_path':actual.relative_to(root).as_posix(),'size':st.st_size,'mtime_ns':st.st_mtime_ns}
            if hash_sources:
                h=hashlib.sha256()
                with actual.open('rb') as f:
                    for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
                rec['sha256']=h.hexdigest()
            records.append(rec)
        commit=None
        if repo_root:
            try:commit=subprocess.check_output(['git','-C',str(repo_root),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
            except (OSError,subprocess.SubprocessError):pass
        folder.mkdir(parents=True,exist_ok=False)
        (folder/'provenance.json').write_text(json.dumps({'sources':records,'dataset_id':dataset_id,'analysis_name':analysis_name,'version':version,'analysis_pc':socket.gethostname(),'created':datetime.datetime.now().isoformat(),'git_commit':commit,'parameters':parameters or {}},indent=2,default=str),encoding='utf-8')
    return folder
