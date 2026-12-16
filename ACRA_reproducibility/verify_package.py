"""Hash/inference/data replay checks; optional source-fit engineering parity."""
from pathlib import Path
import argparse,ast,copy,hashlib,importlib.util,json,subprocess,sys,time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'deployment'))
from decoder import Decoder

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(a):
    started=time.time();torch.set_num_threads(1)
    report={'release':'ACRA-review-20261118','steps':[],'source_training_rerun':False}
    origin=json.loads((ROOT/'ORIGIN_MANIFEST.json').read_text())
    for row in origin['copied_files']:assert sha(ROOT/row['path'])==row['sha256']
    report['origin_hashes_verified']=len(origin['copied_files'])
    fittext=(ROOT/'training/source_fit.py').read_text(encoding='utf8')
    functions={n.name:ast.get_source_segment(fittext,n) for n in ast.parse(fittext).body if isinstance(n,ast.FunctionDef)}
    for row in origin['exact_function_extraction']:
        assert hashlib.sha256(functions[row['function']].encode()).hexdigest()==row['original_function_sha256']
    report['exact_training_functions_verified']=len(origin['exact_function_extraction'])
    replay=[]
    for ds in ('thielen','cv100'):
        bundle=torch.load(ROOT/f'deployment/{ds}/t01.pt',map_location='cpu',weights_only=False)
        with np.load(ROOT/f'deployment/{ds}/t01_inputs.npz') as x:
            for k in range(4):
                for seed in (71,172,273):
                    model=Decoder(bundle,seed,k).fit(x[f'support_k{k}'] if k else None,x[f'labels_k{k}'] if k else None)
                    before={key:value.clone() for key,value in model.state.items()}
                    actual=model.score(x['query']);expected=x[f'expected_s{seed}_k{k}']
                    np.testing.assert_allclose(actual,expected,atol=3e-4,rtol=3e-4)
                    np.testing.assert_array_equal(actual.argmax(-1),expected.argmax(-1))
                    poison=x['query'].copy();poison[1:]*=17
                    np.testing.assert_allclose(actual[0],model.score(poison)[0],atol=2e-6,rtol=2e-6)
                    for key in before:torch.testing.assert_close(before[key],model.state[key],atol=0,rtol=0)
                    replay.append(dict(dataset=ds,k=k,seed=seed,max_score_error=float(abs(actual-expected).max()),predictions_equal=True,query_state_unchanged=True))
    report['deployment_groups']=replay
    for script in ('verify_evidence.py','verify_update_space.py'):
        run=subprocess.run([sys.executable,str(ROOT/'frozen/source'/script)],cwd=ROOT/'frozen',capture_output=True,text=True,timeout=300)
        report['steps'].append(dict(script=script,exit_code=run.returncode,output=run.stdout[-1800:],stderr=run.stderr[-500:]))
        assert run.returncode==0,report['steps'][-1]
    run=subprocess.run([sys.executable,str(ROOT/'training/run_nested.py'),'--help'],capture_output=True,text=True)
    assert run.returncode==0
    report['training_entrypoint_imported']=True
    if a.cv100_processed:
        sys.path.insert(0,str(ROOT/'training'))
        import run_nested as T
        manifest=json.loads((a.cv100_processed/'manifest.json').read_text());raw={}
        for row in manifest['subjects']:
            p=a.cv100_processed/Path(row['file']).name
            assert sha(p)==row['sha256']
            with np.load(p) as x:raw[row['subject']]={key:x[key] for key in x.files}
        d=torch.tensor(np.load(ROOT/'inputs/cv100/design.npy'));ids=list(range(2,13))
        fitted,_=T.role_fit(raw,ids,d,'cv100',torch.device('cpu'))
        expected=torch.load(ROOT/'deployment/cv100/t01.pt',map_location='cpu',weights_only=False)
        errors={}
        for seed in ('71','172','273'):
            for key in ('h','logp','logw'):
                z=fitted['states'][seed][key];v=expected['states'][seed][key]
                errors[f'{seed}_{key}']=float(abs(z-v).max())
                # CPU/GPU optimizer paths can accumulate small rounding errors.
                np.testing.assert_allclose(z,v,atol=2e-3,rtol=2e-3)
        np.testing.assert_allclose(fitted['source_ea'],expected['source_ea'],atol=1e-10,rtol=1e-10)
        np.testing.assert_allclose(fitted['weight'],expected['weight'],atol=2e-5,rtol=2e-5)
        for key in ('g','b','xx'):np.testing.assert_allclose(fitted['reference'][key],expected['reference'][key],atol=2e-4,rtol=2e-4)
        report['source_training_rerun']=True
        report['source_fit_engineering_parity']={'dataset':'cv100','target_excluded':1,'source_ids':ids,'seeds':[71,172,273],'steps_each':160,'max_errors':errors,'scope':'One outer source fit, no inner search or new reported accuracy; original processed files supplied locally and not bundled.'}
    report.update(status='passed',seconds=time.time()-started)
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2))
    print(json.dumps({'status':report['status'],'deployment_groups':len(replay),'origin_hashes':report['origin_hashes_verified'],'source_training_rerun':report['source_training_rerun'],'seconds':report['seconds']}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,default=ROOT/'verification_report.json');p.add_argument('--cv100-processed',type=Path);main(p.parse_args())
