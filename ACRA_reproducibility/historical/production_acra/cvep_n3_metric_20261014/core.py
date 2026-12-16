# Functions extracted from original modules; public libraries untouched.
import hashlib
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F
from scipy.linalg import eigh
KS=(1,3)
STEPS=(0,40,80,120,160)
LAMBDAS=(None,.01,.1,1.,10.)
MODES=('balanced_supervised','balanced_adapt_only','balanced_meta')
PERIODS=2
LAGS=np.arange(0,.401,.02)
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()

def trial_onsets(events, sfreq, n_samples):
    if sfreq != 512:
        raise ValueError('Frozen protocol expects 512 Hz')
    samples = np.asarray(events)[:, 0].astype(int)
    if len(samples) < 300 or np.any(np.diff(samples) <= 0):
        raise ValueError('Missing or unordered cycle triggers')
    breaks = np.flatnonzero((np.diff(samples) < 1.8*sfreq) | (np.diff(samples) > 2.4*sfreq)) + 1
    starts = np.r_[0, breaks]
    counts = np.diff(np.r_[starts, len(samples)])
    if len(starts) != 20 or not np.isin(counts, [15, 16]).all():
        raise ValueError('Expected 20 complete trials with 15 or 16 cycle triggers; inspect metadata before scoring')
    onsets = samples[starts]
    if np.any(np.diff(onsets) < 31.5*sfreq) or onsets[-1] + 31.5*sfreq > n_samples:
        raise ValueError('Overlapping/incomplete original trial')
    return onsets

def normalize(x):
    x=x-x.mean(-1,keepdims=True)
    return x/np.maximum(x.std(axis=(-1,-2),keepdims=True),1e-12)

def whitening(support):
    cov=np.einsum('nct,ndt->cd',support,support)/(len(support)*support.shape[-1])
    cov+=max(np.trace(cov)/len(cov)*.01,1e-12)*np.eye(len(cov))
    vals,vecs=eigh(cov)
    return (vecs/np.sqrt(np.maximum(vals,1e-12)))@vecs.T

def corr_scores(query,templates):
    q=query.reshape(len(query),-1);t=templates.reshape(len(templates),-1)
    q=q-q.mean(1,keepdims=True);t=t-t.mean(1,keepdims=True)
    return q@t.T/np.maximum(np.linalg.norm(q,axis=1)[:,None]*np.linalg.norm(t,axis=1),1e-12)

def regression(design,labels,eeg):
    a=design[labels].flatten(0,1);b=eeg.transpose(1,2).flatten(0,1)
    return a.T@a/len(a),a.T@b/len(a)

def response(prior,gram,cross,lam):
    return prior+torch.linalg.solve(gram+lam*torch.eye(len(gram)),cross-gram@prior)

def logits(h,d,q):
    templates=torch.einsum('ktp,pc->kct',d,h)
    q=q.flatten(1);t=templates.flatten(1)
    return 10*F.normalize(q-q.mean(1,keepdim=True),dim=1)@F.normalize(t-t.mean(1,keepdim=True),dim=1).T

def whole_trial_split(block, labels, original_trial_ids, k):
    block, labels, ids = map(np.asarray, (block, labels, original_trial_ids))
    if k not in (1, 3):
        raise ValueError('Only k1/3 independent trials; k5/10 leaves no frozen query')
    if block.shape != (100,) or labels.shape != (100,) or ids.shape != (100,):
        raise ValueError('Expected exactly 100 original trials, one epoch per trial')
    if len(set(ids.tolist())) != 100:
        raise ValueError('Repeated original trial IDs: cycle-level splitting forbidden')
    if not np.array_equal(np.unique(block), np.arange(1, 6)):
        raise ValueError('Expected five acquisition blocks')
    for b in range(1, 6):
        if not np.array_equal(np.sort(labels[block == b]), np.arange(20)):
            raise ValueError('Each block must have each of 20 classes exactly once')
    support = np.flatnonzero(block <= k)
    query = np.flatnonzero(block == 5)
    assert len(support) == 20 * k and len(query) == 20
    assert not set(ids[support]).intersection(ids[query])
    return support, query

def loso_roles(target):
    if target not in range(1, 31):
        raise ValueError('Expected subject ID 1..30')
    source = [s for s in range(1, 31) if s != target]
    held_groups = [g.tolist() for g in np.array_split(source, 5)]
    inner = [{'train': [s for s in source if s not in held], 'held': held} for held in held_groups]
    return {'target': target, 'source': source, 'inner': inner}

@dataclass
class Episode:
    support: torch.Tensor
    support_labels: torch.Tensor
    query: torch.Tensor
    gram: torch.Tensor
    cross: torch.Tensor

@dataclass
class Source:
    gram: torch.Tensor
    cross: torch.Tensor
    episodes: dict
    query_labels: torch.Tensor

def make_episode(support, support_labels, query, d):
    s = normalize(np.asarray(support, dtype=float))
    q = normalize(np.asarray(query, dtype=float))
    w = whitening(s)
    s = torch.tensor(np.einsum('dc,nct->ndt', w, s), dtype=torch.float32)
    q = torch.tensor(np.einsum('dc,nct->ndt', w, q), dtype=torch.float32)
    sy = torch.tensor(support_labels, dtype=torch.long)
    g, b = regression(d, sy, s)
    return Episode(s, sy, q, g, b)

def make_source(raw, d):
    x, y, block, ids = (raw[n] for n in ('X', 'y', 'block', 'trial_ids'))
    episodes = {}
    for k in KS:
        si, qi = whole_trial_split(block, y, ids, k)
        episodes[k] = make_episode(x[si], y[si], x[qi], d)
    included = np.flatnonzero(block != 4)
    xx = normalize(x[included].astype(float))
    xx = torch.tensor(np.einsum('dc,nct->ndt', whitening(xx), xx), dtype=torch.float32)
    g, b = regression(d, torch.tensor(y[included], dtype=torch.long), xx)
    return Source(g, b, episodes, torch.tensor(y[qi], dtype=torch.long))

def train(sources, d, mode, steps=STEPS):
    if mode not in MODES or steps[0] != 0:
        raise ValueError('Unknown training mode/checkpoint schedule')
    g = torch.stack([s.gram for s in sources.values()]).mean(0)
    b = torch.stack([s.cross for s in sources.values()]).mean(0)
    h0 = torch.linalg.solve(g + .1*torch.eye(len(g)), b)
    h = torch.nn.Parameter(h0.clone())
    optimizer = torch.optim.AdamW([h], lr=.005, weight_decay=.001)
    states = [h.detach().clone()]
    for step in range(1, max(steps)+1):
        k = KS[(step-1) % len(KS)]
        losses = []
        for source in sources.values():
            t = source.episodes[k]
            ce = F.cross_entropy(logits(h, d, torch.cat([t.support, t.query])),
                                 torch.cat([t.support_labels, source.query_labels]))
            adapted = F.cross_entropy(logits(response(h, t.gram, t.cross, .1), d, t.query), source.query_labels)
            losses.append(2*ce if mode == 'balanced_supervised' else adapted if mode == 'balanced_adapt_only' else ce+adapted)
        loss = torch.stack(losses).mean() + .01*(h-h0).square().mean()
        optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_([h], 5.)
        optimizer.step()
        if step in steps:
            states.append(h.detach().clone())
    return states

def held_grid(states, d, held):
    # Preserve individual held people; uneven fold sizes must not reweight them.
    grid = np.zeros((len(held), len(states), len(KS), len(LAMBDAS)))
    with torch.no_grad():
        for si, source in enumerate(held.values()):
            for ei, h in enumerate(states):
                for ki, k in enumerate(KS):
                    t = source.episodes[k]
                    for li, lam in enumerate(LAMBDAS):
                        hh = h if lam is None else response(h, t.gram, t.cross, lam)
                        grid[si, ei, ki, li] = float((logits(hh, d, t.query).argmax(1) == source.query_labels).float().mean())
    return grid

def select(grids, steps=STEPS):
    # Concatenate people, not average the five unequal group means.
    all_people = np.concatenate(grids, axis=0)
    mean = all_people.mean(0)
    choices = {}
    for ki, k in enumerate(KS):
        ei, li = np.unravel_index(mean[:, ki, :].argmax(), (len(steps), len(LAMBDAS)))
        choices[k] = {'index': int(ei), 'step': steps[ei], 'lambda': LAMBDAS[li], 'source_accuracy': float(mean[ei, ki, li])}
    return choices

def design(codes, times):
    """Frozen 42-column onset/offset basis, evaluated on 512 Hz sample times."""
    designs = []
    for code in codes:
        sequence = np.tile(code, PERIODS)
        events = np.arange(len(sequence)) / 60.
        change = np.diff(np.r_[0., (sequence + 1) / 2])
        columns = []
        for sign in (1, -1):
            for lag in LAGS:
                dt = times[:, None] - events[None, :] - lag
                basis = np.exp(-.5 * (dt / .012) ** 2) * (times[:, None] >= events[None, :])
                columns.append(basis @ np.maximum(sign * change, 0))
        designs.append(np.stack(columns, 1))
    return np.asarray(designs, dtype=np.float32)

def stimulus(codes, n_times):
    """Public-library stimulus matrix in {0,1}: two periods at 512 Hz."""
    out = np.zeros((n_times, len(codes)), dtype=np.float64)
    grid = np.arange(n_times)
    for k in range(len(codes)):
        sequence = np.tile(codes[k], PERIODS)
        edges = np.round(np.arange(len(sequence)) * (512 / 60.)).astype(int)
        index = np.clip(np.searchsorted(edges, grid, 'right') - 1, 0, len(sequence) - 1)
        out[:, k] = sequence[index]
    return (out + 1) / 2

def inverse_root(cov,shrink=.1):
    scale=max(float(np.trace(cov)/len(cov)),1e-12)
    vals,vecs=np.linalg.eigh((cov+cov.T)/2+shrink*scale*np.eye(len(cov)))
    return (vecs/np.sqrt(np.maximum(vals,1e-12)))@vecs.T

def fit(design,support,labels):
    d=np.asarray(design,dtype=np.float64);x=np.asarray(support,dtype=np.float64)
    dc=d-d.mean(1,keepdims=True);xx=x-x.mean(2,keepdims=True)
    a=dc[labels].reshape(-1,d.shape[2]);b=xx.transpose(0,2,1).reshape(-1,x.shape[1])
    gd=a.T@a/len(a);gx=b.T@b/len(b);cross=a.T@b/len(a)
    rd=inverse_root(gd);rx=inverse_root(gx)
    u,s,v=np.linalg.svd(rd@cross@rx,full_matrices=False)
    return {'design_weights':rd@u,'eeg_weights':rx@v.T,'canonical_values':s}

def score(model,design,query,n_components):
    d=np.asarray(design,dtype=np.float64);q=np.asarray(query,dtype=np.float64)
    n=min(n_components,len(model['canonical_values']))
    if n<1:raise ValueError('positive component count')
    template=np.einsum('ktp,pr->ktr',d-d.mean(1,keepdims=True),model['design_weights'][:,:n])
    features=np.einsum('nct,cr->ntr',q-q.mean(2,keepdims=True),model['eeg_weights'][:,:n])
    template=template/np.maximum(np.linalg.norm(template,axis=1,keepdims=True),1e-12)
    features=features/np.maximum(np.linalg.norm(features,axis=1,keepdims=True),1e-12)
    weights=model['canonical_values'][:n]**2;weights=weights/max(weights.sum(),1e-12)
    return np.einsum('ntr,ktr,r->nk',features,template,weights)

@dataclass
class ScoreCache:
    cross: torch.Tensor
    gram: torch.Tensor
    sums: torch.Tensor
    samples: int
    channels: int

def compress(d,x):
    flat=x.flatten(1)
    centered=F.normalize(flat-flat.mean(1,keepdim=True),dim=1).reshape_as(x)
    return ScoreCache(torch.einsum('nct,ktp->nkpc',centered,d),
                      torch.einsum('ktp,ktr->kpr',d,d),d.sum(1),x.shape[-1],x.shape[1])

def fast_scores(h,cache):
    numerator=torch.einsum('nkpc,pc->nk',cache.cross,h)
    raw_square=torch.einsum('kpr,pc,rc->k',cache.gram,h,h)
    global_sum=cache.sums@h.sum(1)
    centered_square=raw_square-global_sum.square()/(cache.samples*cache.channels)
    norm=centered_square.clamp_min(0).sqrt().clamp_min(1e-12)
    return 10*numerator/norm[None]

