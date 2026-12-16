"""Read immutable old protocol/data modules and pinned public code."""
import hashlib,importlib.util,json,sys
from pathlib import Path
R=Path(__file__).resolve().parent;B=Path('/home/cn/chenneng')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,name):
 sp=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
def verify():
 f=json.loads((R/'frozen_plan.json').read_text())
 for name,value in f['files'].items():assert sha(R/name)==value,(name,'frozen hash changed')
 for rec in json.loads((R/'upstream_manifest.json').read_text())['files']:assert sha(R/'upstream'/rec['file'])==rec['sha256']
 return sha(R/'frozen_plan.json')
def public():return load(R/'upstream/decoders.py','pinned_public_decoders')
def dataset(ds):
 old=load(B/'cvep_n3_ablation_20261019/run.py','public_old_protocol')
 data=old.Data('thielen') if ds=='thielen' else load(B/'cvep_cv100_strict_20261029/dataset.py','public_cv100_protocol').N3Data(alignment='EA')
 return data
