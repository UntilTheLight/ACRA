"""Inference from one locked LOSO state; no target statistics at k0."""
import argparse,json
from pathlib import Path
import numpy as np
from decoder import Decoder

def load_decoder(root,dataset,fold,seed,k):
    root=Path(root)
    with np.load(root/'checkpoints'/dataset/f't{fold:02d}.npz',allow_pickle=False) as z:
        ch=json.loads(str(z['choices_json'].item()))[str(k)]
        return Decoder(np.load(root/'designs'/f'{dataset}.npy'),z[f'{seed}_h'],z[f'{seed}_logp'],z[f'{seed}_logw'],z['source_ea'],{key:z['reference_'+key] for key in ('g','b','xx')},z['weight'],ch['strength'],ch['mix'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['thielen','cv100'],required=True);p.add_argument('--fold',type=int,required=True);p.add_argument('--seed',type=int,choices=[71,172,273],required=True);p.add_argument('--k',type=int,choices=range(4),required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    model=load_decoder(Path(__file__).resolve().parent,a.dataset,a.fold,a.seed,a.k)
    with np.load(a.input,allow_pickle=False) as z:
        query=z['query']
        if a.k:
            support=z['support'];labels=z['support_labels'];classes=20 if a.dataset=='thielen' else 4
            assert support.shape[0]==a.k*classes
            assert np.array_equal(np.bincount(labels,minlength=classes),np.repeat(a.k,classes))
            model.fit(support,labels)
        else:model.fit()
        scores=model.score(query)
    # Query labels are never read; caller evaluates predictions separately.
    np.savez_compressed(a.output,scores=scores,predictions=scores.argmax(-1))
    print('SCORED',len(scores),'trials; source state unchanged by query')

if __name__=='__main__':main()
