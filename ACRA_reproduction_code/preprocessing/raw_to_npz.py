"""Convert the original public GDF/EEGLAB records to ACRA training NPZs.

No EA, normalization, source fit, model selection or query fitting is performed.
Original file hashes, official labels and exact frozen array digests are enforced.
"""
import argparse,hashlib,json,sys,warnings,platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
from pymatreader import read_mat
from scipy.signal import butter,sosfiltfilt
import mne
PACKAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PACKAGE))
from preprocessing.verify_inputs import verify
from reproduction_inputs import STIMULUS_BITS, design_bytes, manifest_bytes
CHANNELS={'thielen':['Fpz','T7','O1','POz','Oz','Iz','O2','T8'],'cv100':['O1','O2','Oz','Pz','P3','P4','P8','P7']}
MAPPING={'AF3':'Fpz','F3':'T7','FC5':'O1','P7':'POz','P8':'Oz','FC6':'Iz','F4':'O2','AF4':'T8'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require_hash(p,digest):
 if not p.is_file() or sha(p)!=digest:raise ValueError(f'Raw identity mismatch: {p}')
def trial_onsets(events,sfreq,n_samples):
 if sfreq!=512:raise ValueError('Expected 512 Hz')
 samples=np.asarray(events)[:,0].astype(int)
 if len(samples)<300 or np.any(np.diff(samples)<=0):raise ValueError('Missing or unordered cycle triggers')
 breaks=np.flatnonzero((np.diff(samples)<1.8*sfreq)|(np.diff(samples)>2.4*sfreq))+1
 starts=np.r_[0,breaks];counts=np.diff(np.r_[starts,len(samples)])
 if len(starts)!=20 or not np.isin(counts,[15,16]).all():raise ValueError('Expected 20 complete trials, 15/16 cycle triggers')
 onsets=samples[starts]
 if np.any(np.diff(onsets)<31.5*sfreq) or onsets[-1]+31.5*sfreq>n_samples:raise ValueError('Incomplete/overlapping original trial')
 return onsets
def thielen(root,row,dest):
 epochs=[];labels=[];blocks=[];ids=[];raw_records=[]
 for block,r in enumerate(row['raw_files'],1):
  gp=root/r['gdf'];lp=root/r['labels'];require_hash(gp,r['gdf_sha256']);require_hash(lp,r['label_sha256'])
  raw=mne.io.read_raw_gdf(gp,stim_channel='status',preload=True,verbose='ERROR')
  try:
   if not set(MAPPING).issubset(raw.ch_names) or raw.info['sfreq']!=512:raise ValueError('Unexpected GDF layout')
   raw.rename_channels(MAPPING);events=mne.find_events(raw,verbose='ERROR');events[:,0]-=raw.first_samp
   onsets=trial_onsets(events,raw.info['sfreq'],raw.n_times)
   if onsets.tolist()!=r['onsets']:raise ValueError('Trial onset identity mismatch')
   raw.pick_channels(CHANNELS['thielen'],ordered=True)
   # Explicit values reproduce the original MNE1.12.1 defaults (1691 taps).
   raw.filter(1.,60.,filter_length=1691,l_trans_bandwidth=1.,h_trans_bandwidth=15.,method='fir',phase='zero',fir_window='hamming',fir_design='firwin',pad='reflect_limited',verbose='ERROR')
   y=np.asarray(read_mat(lp)['v']).flatten().astype(int)-1
   if not np.array_equal(np.sort(y),np.arange(20)):raise ValueError('Official labels invalid')
   eeg=raw.get_data()
   if any(t<0 or t+2150>eeg.shape[1] for t in onsets):raise ValueError('Incomplete 4.2s trial')
   epochs.append(np.stack([eeg[:,t:t+2150] for t in onsets]).astype(np.float32));labels.append(y);blocks.append(np.full(20,block));ids.extend([f's{row["subject"]:02d}_b{block}_t{i:02d}' for i in range(20)])
   raw_records.append(dict(gdf=str(gp),gdf_sha256=sha(gp),labels=str(lp),label_sha256=sha(lp),onsets=onsets.tolist()))
  finally:raw.close()
 np.savez_compressed(dest,X=np.concatenate(epochs),y=np.concatenate(labels),block=np.concatenate(blocks),trial_ids=np.array(ids))
 return raw_records
def cv100(root,row,dest):
 sid=row['subject'];p=root/f'P{sid}/P{sid}_mseq100.set';fdt=p.with_suffix('.fdt');require_hash(p,row['source_set_sha256']);require_hash(fdt,row['source_fdt_sha256'])
 # P6 .set names a P13 .fdt internally; MNE's documented same-basename
 # fallback reads P6_mseq100.fdt. Do not edit either original file.
 with warnings.catch_warnings(record=True) as caught:
  warnings.simplefilter('always');raw=mne.io.read_raw_eeglab(p,preload=False,verbose='ERROR')
 try:
  if raw.info['sfreq']!=500:raise ValueError('Expected 500Hz')
  anns=[i for i,d in enumerate(raw.annotations.description) if '_' in d and not any(t in d for t in ['collects','iti'])]
  if len(anns)!=60:raise ValueError('Expected 60 original mseq100 trials')
  y=[];starts=[];x=[];code={};sos=butter(4,[1,60],btype='bandpass',fs=500,output='sos')
  for i in anns:
   desc=str(raw.annotations.description[i]);text,label=desc.rsplit('_',1);label=int(label)-1
   if label not in range(4):raise ValueError('Invalid official label')
   bits=np.array(list(map(int,text.replace('\n','').replace('[','').replace(']','').replace(' ','').replace('.','').replace('2',''))),dtype=np.uint8)
   if bits.shape!=(132,) or not np.isin(bits,[0,1]).all():raise ValueError('Invalid official code')
   if label in code:np.testing.assert_array_equal(bits,code[label])
   else:code[label]=bits
   start=int(raw.time_as_index([raw.annotations.onset[i]],use_rounding=True)[0])
   if start+1100>raw.n_times:raise ValueError('Incomplete trial')
   trial=raw.get_data(picks=CHANNELS['cv100'],start=start,stop=start+1100)
   if trial.shape!=(8,1100):raise ValueError('Invalid EEG shape')
   x.append(sosfiltfilt(sos,trial,axis=-1)*1e6);y.append(label);starts.append(start)
  y=np.array(y,dtype=np.int64);blocks=np.repeat(np.arange(1,16),4)
  if (y+1).tolist()!=row['official_labels']:raise ValueError('Official label identity failed')
  for block in range(1,16):
   if sorted(y[blocks==block])!=list(range(4)):raise ValueError('Invalid block label balance')
  if np.diff(starts).min()<1100:raise ValueError('Trial overlap')
  np.savez_compressed(dest,X=np.array(x,dtype=np.float32),y=y,block=blocks,trial_ids=sid*1000+np.arange(60),onsets=np.array(starts))
  return [dict(set=str(p),set_sha256=sha(p),fdt=str(fdt),fdt_sha256=sha(fdt),onsets=starts,warnings=[str(w.message) for w in caught])],np.stack([code[i] for i in range(4)])
 finally:raw.close()
def main(a):
 expected=mne.__version__=='1.12.1'
 if not expected:raise RuntimeError(f'MNE 1.12.1 required; found {mne.__version__}. See README.md for pinned dependencies.')
 manifest_payload=manifest_bytes(a.dataset)
 manifest=json.loads(manifest_payload);subjects=a.subjects or [r['subject'] for r in manifest['subjects']]
 if len(set(subjects))!=len(subjects) or not set(subjects)<=set(r['subject'] for r in manifest['subjects']):raise ValueError('Invalid subject selection')
 design_payload=design_bytes(a.dataset)
 a.output_dir.mkdir(parents=True,exist_ok=False)
 (a.output_dir/'processed_manifest.json').write_bytes(manifest_payload)
 (a.output_dir/'design.npy').write_bytes(design_payload)
 rows=[]
 expected_codes=np.array([list(map(int, bits)) for bits in STIMULUS_BITS['cv100']],dtype=np.uint8) if a.dataset=='cv100' else None
 for row in manifest['subjects']:
  if row['subject'] not in subjects:continue
  dest=a.output_dir/Path(row['file']).name
  if a.dataset=='thielen':receipt=thielen(a.raw_root,row,dest)
  else:
   receipt,current=cv100(a.raw_root,row,dest)
   np.testing.assert_array_equal(current,expected_codes)
  rows.append(dict(subject=row['subject'],file=dest.name,sha256=sha(dest),raw=receipt));print('PREPARED',a.dataset,row['subject'],flush=True)
 result=verify(a.output_dir,a.dataset,'array-exact',require_complete=len(subjects)==len(manifest['subjects']))
 import scipy
 receipt=dict(format='acra_raw_to_npz_v1',dataset=a.dataset,subjects=rows,environment=dict(python=platform.python_version(),mne=mne.__version__,numpy=np.__version__,scipy=scipy.__version__,pymatreader=version("pymatreader")),preprocessor_sha256=sha(__file__),verification=result,EA_applied=False,query_fit=False,raw_files_modified=False)
 (a.output_dir/'preprocessing_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print('EXACT_ARRAY_VERIFIED',a.dataset,len(rows),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=['thielen','cv100'],required=True);p.add_argument('--raw-root',type=Path,required=True,help='Thielen root containing sourcedata/; or extracted 4Class-CVEP containing P1/..P12/');p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--subjects',nargs='+',type=int);main(p.parse_args())
