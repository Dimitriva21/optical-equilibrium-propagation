"""Numerical Wine runs (Tables S4-S5, Figures S3-S4).

python Wine/run/wine.py                 # all 720 runs
python Wine/run/wine.py --run-id ID     # one run, ID as in Wine/data/runs.csv
"""
from pathlib import Path
import argparse
import csv
import json
import math
import sys

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parents[1]
DATA=HERE/'data'
sys.path.insert(0,str(REPO/'src-optic'))
RANKS=[1,2,3,4,6,8,12,20,32,64]
BITS=[2,3,4,6,8,12]


def jobs():
    """The 720 runs: 20 seeds per setting; settings shared by several studies are run once."""
    unique={}
    def add(mode,free,nudge,rank,bits,seed,regime='numerical'):
        job=dict(mode=mode,free=free,nudge=nudge,rank=rank,bits=bits,seed=seed,regime=regime)
        unique[run_id(job)]=job
    for seed in range(190000,190020):
        for mode in ['binary','continuous']:
            add(mode,40,10,20,None,seed)
            for rank in RANKS:add(mode,100,50,rank,None,seed)
            for bits in BITS:add(mode,100,50,20,bits,seed)
        add('binary',10,5,20,None,seed)
    for seed in range(120000,120020):add('binary',10,5,20,None,seed,'reconstruction')
    assert len(unique)==720
    return list(unique.values())


def run_id(job):
    if job['regime']=='reconstruction':return f"reconstruction_seed{job['seed']}"
    bits='float' if job['bits'] is None else f"bits{job['bits']:02d}"
    return f"{job['mode']}_free{job['free']:03d}_nudge{job['nudge']:02d}_K{job['rank']:03d}_{bits}_seed{job['seed']}"


def configuration(job):
    reconstruction=job['regime']=='reconstruction'
    continuous=job['mode']=='continuous'
    rates=[[.003] if continuous else {'tau':5e-8,'gamma':1e-4},[.02]]
    return dict(implementation='original',
        data=dict(batch_size=2,encoding=[-1,1],shuffle=True,normalize='minmax',test_ratio=.2,units_per_class=1),
        architecture=dict(dim_active=[13,3],dim_suphid=[5],dim_rank=[job['rank']],
            init_states='non_zero' if reconstruction else 'zero',
            init_param='paper_binary',
            dtype='float32' if reconstruction else 'float64',
            rng_backend='torch' if reconstruction else 'numpy',
            lambda_denominator='dynamic', lambda_std_scale=1. if reconstruction else .5,
            fixed_inputs=True, pattern_limit=1. if continuous else None,
            quant_param=['limit',math.pi/2] if job['bits'] is None else ['bit',job['bits']]),
        hamiltonian=dict(potential_k=2,potential_constant=2. if reconstruction else 1.,potential_phase=0.,
                         type_diag='Slower-diag',exact_impl=False,layer_prefactor=1.,
                         activation_limit=math.pi/2),
        eta_list=rates,
        training=dict(epochs=4 if reconstruction else 20,n_free=job['free'],n_clamp=job['nudge'],
            epsilon=.05 if reconstruction else .1,beta=.9 if reconstruction else .1,
            eta_list=rates,l2=[0.,.001] if reconstruction else [0.,0.],verbose=0,
            method_inf='basic',method_lr=['adam' if continuous else 'bop_binary','basic']))


def arrays():
    with (DATA/'wine.csv').open(newline='',encoding='utf8') as stream:rows=list(csv.DictReader(stream))
    x=np.array([[float(v) for k,v in row.items() if k!='target'] for row in rows],dtype=np.float64)
    labels=np.array([int(row['target']) for row in rows])
    order=np.random.RandomState(42).permutation(len(x));train,test=order[:142],order[142:]
    low,high=x[train].min(0),x[train].max(0)
    features=2*(x-low)/(high-low)-1
    targets=-np.ones((len(x),3));targets[np.arange(len(x)),labels]=1
    return features,targets,labels,train,test,low,high


def build(job):
    import torch
    from common import build_model,seed
    from data_loader import NumpyPermutationSampler
    reconstruction=job['regime']=='reconstruction'
    cfg=configuration(job)

    seed({'seed_policy':{'configuration_seed':42}},'cpu')
    if reconstruction:
        from data_loader import load_csv_dataset_train_test
        train,test=load_csv_dataset_train_test(str(DATA/'wine.csv'),'target',2,True,'minmax',3,[-1,1],1,.2)
    else:
        x,y,_,ti,vi,*_=arrays()
        dataset=torch.utils.data.TensorDataset(torch.from_numpy(x[ti]),torch.from_numpy(y[ti]))
        train=torch.utils.data.DataLoader(dataset,batch_size=2,sampler=NumpyPermutationSampler(dataset))
        test=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(x[vi]),torch.from_numpy(y[vi])),batch_size=2)
    model=build_model(cfg,torch.device('cpu'))
    seed({'seed_policy':{'configuration_seed':job['seed']}},'cpu')
    model.network.reset_parameters()
    return model,train,test,cfg


def packed(state):return np.concatenate([state[0][0].numpy(),state[0][1].numpy(),state[1][0].numpy()],axis=1)


def fit(job,output):
    from common import training_arguments
    output=Path(output).resolve()
    if any(output.is_relative_to(p) for p in [DATA,REPO/'src-optic']):
        raise ValueError('Choose an output folder outside Wine/data and src-optic')
    run=run_id(job);path=output/'runs'/(run+'.npz');settings=output/'settings'/(run+'.json')
    record=dict(run_id=run,**job,epochs=configuration(job)['training']['epochs'],array_file='runs/'+run+'.npz')
    if path.exists():
        assert json.loads(settings.read_text())==dict(job=job,configuration=configuration(job))
        with np.load(path,allow_pickle=False) as z:record['accuracy_percent']=float(100*np.mean(z['predictions']==z['true_classes']))
        return record
    model,train,test,cfg=build(job)
    initial_xi=model.network.param[0][0].numpy().copy();initial_amplitudes=model.network.param[1][0].numpy().copy()
    initial_coupling=model.hamiltonian.coupling(model.network.param).numpy().copy()
    reconstruction=job['regime']=='reconstruction'
    observed=model.full_training(train,testing=False,details=2 if reconstruction else 0,
                                 **training_arguments(cfg))
    evaluated=model.full_inference(test,job['free'],cfg['training']['epsilon'],True)
    path.parent.mkdir(parents=True,exist_ok=True);settings.parent.mkdir(parents=True,exist_ok=True)
    x,y,labels,ti,vi,low,high=arrays()
    np.savez_compressed(path,predictions=evaluated['predictions'].numpy(),true_classes=evaluated['true_classes'].numpy(),
        output=evaluated['results'].numpy(),training_loss=np.asarray(observed['costs']),
        xi=model.network.param[0][0].numpy(),amplitudes=model.network.param[1][0].numpy(),
        initial_xi=initial_xi,initial_amplitudes=initial_amplitudes,initial_coupling=initial_coupling,
        train_indices=ti,test_indices=vi,normalization_minimum=low,normalization_maximum=high)
    if reconstruction:
        history=observed['hist_states_free'][-1]
        np.savez_compressed(output/f'free_final_epoch4_seed{job["seed"]}.npz',
            initial_state=packed(history[0]),recorded_stop=packed(history[-1]),
            modified_coupling=model.hamiltonian.coupling(observed['hist_param'][-2]).numpy().copy(),
            epsilon=np.array(.05),alpha=np.array(2.),seed=np.array(job['seed']))
    settings.write_text(json.dumps(dict(job=job,configuration=cfg),indent=2),encoding='utf8')
    record['accuracy_percent']=100*int((evaluated['predictions']==evaluated['true_classes']).sum())/36
    return record


def run_all(selected=None,output=None):
    output=Path(output or REPO/'outputs/Wine')
    records=[]
    for i,job in enumerate(selected or jobs()):
        records.append(fit(job,output))
        print(f'{i+1}: {run_id(job)}: {records[-1]["accuracy_percent"]:.2f}%',flush=True)
    pd.DataFrame(records).to_csv(output/'runs.csv',index=False)
    pieces=sorted(output.glob('free_final_epoch4_seed*.npz'))
    if len(pieces)==20:
        values=[dict(np.load(p,allow_pickle=False)) for p in pieces]
        np.savez_compressed(output/'free_final_epoch4.npz',
            initial_state=np.concatenate([v['initial_state'] for v in values]),
            recorded_stop=np.concatenate([v['recorded_stop'] for v in values]),
            modified_coupling=np.concatenate([np.repeat(v['modified_coupling'][None],2,axis=0) for v in values]),
            epsilon=np.array(.05),alpha=np.array(2.),epoch=np.array(4),batch_index=np.array(70),
            run_index=np.repeat(np.arange(20),2))
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id');parser.add_argument('--output',type=Path)
    args=parser.parse_args();selected=[j for j in jobs() if args.run_id is None or run_id(j)==args.run_id]
    if not selected:parser.error('Unknown run ID')
    run_all(selected,args.output)
