"""Retrieve only original public files; never perform model/outcome selection."""
import argparse,hashlib,json,sys,urllib.request,zipfile,shutil
from pathlib import Path
PACKAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PACKAGE))
from reproduction_inputs import manifest_bytes
THIELEN_BASE='https://public.data.ru.nl/dcc/DSC_2018.00122_448_v3/'
CV_URL='https://zenodo.org/records/8255618/files/4Class-CVEP.zip'
CV_MD5='51aafc3d0a0a7e91244e2743043c5950'
def digest(p,kind='sha256'):
 h=hashlib.new(kind)
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def download(url,path,expected,kind='sha256'):
 path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():
  if digest(path,kind)!=expected:raise ValueError(f'Existing raw file checksum differs: {path}')
  return
 part=path.with_name(path.name+'.part')
 with urllib.request.urlopen(url,timeout=120) as response,part.open('wb') as out:shutil.copyfileobj(response,out)
 if digest(part,kind)!=expected:raise ValueError(f'Download checksum differs: {part}')
 part.replace(path)
def main(a):
 manifest=json.loads(manifest_bytes(a.dataset));subjects=a.subjects or [r['subject'] for r in manifest['subjects']]
 if len(set(subjects))!=len(subjects) or not set(subjects)<=set(r['subject'] for r in manifest['subjects']):raise ValueError('Invalid subject selection')
 a.output_dir.mkdir(parents=True,exist_ok=True)
 if a.dataset=='thielen':
  for row in manifest['subjects']:
   if row['subject'] not in subjects:continue
   for r in row['raw_files']:
    for key,hashkey in [('gdf','gdf_sha256'),('labels','label_sha256')]:download(THIELEN_BASE+r[key],a.output_dir/r[key],r[hashkey])
   print('VERIFIED_DOWNLOAD',a.dataset,row['subject'],flush=True)
 else:
  archive=a.output_dir/'4Class-CVEP.zip';download(CV_URL,archive,CV_MD5,'md5')
  with zipfile.ZipFile(archive) as z:
   by_id={r['subject']:r for r in manifest['subjects']}
   for s in subjects:
    for suffix,key in (('.set','source_set_sha256'),('.fdt','source_fdt_sha256')):
     name=f'4Class-CVEP/P{s}/P{s}_mseq100{suffix}';dest=a.output_dir/name
     # Known member names only: no untrusted generic extractall operation.
     dest.parent.mkdir(parents=True,exist_ok=True)
     expected=by_id[s][key]
     if dest.exists():
      if digest(dest)!=expected:raise ValueError(f'Existing extracted file checksum differs: {dest}')
      continue
     part=dest.with_name(dest.name+'.part')
     with z.open(name) as src,part.open('wb') as out:shutil.copyfileobj(src,out)
     if digest(part)!=expected:raise ValueError(f'Extracted file checksum differs: {part}')
     part.replace(dest)
    print('EXTRACTED',a.dataset,s,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=['thielen','cv100'],required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--subjects',nargs='+',type=int);main(p.parse_args())
