#!/usr/bin/env python3
"""Exploratory fit improvements on the unchanged held-out observations."""
from __future__ import annotations
import argparse
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import yaml

ROOT=Path(__file__).resolve().parents[2]


def seed_folds(groups, repeats, count, seed):
    result=[]
    for repeat in range(repeats):
        rng=np.random.default_rng(seed+997*repeat);bins=[[] for _ in range(count)]
        for group in np.unique(groups):
            indices=rng.permutation(np.flatnonzero(groups==group));offset=int(rng.integers(count))
            for j,index in enumerate(indices):bins[(j+offset)%count].append(int(index))
        for bucket in bins:
            if bucket:
                valid=np.asarray(sorted(bucket));train=np.setdiff1d(np.arange(len(groups)),valid)
                if len(train):result.append((train,valid))
    return result


def transform(y,name,scale):
    if name=='identity':return y
    if name=='log10':return np.log10(y)
    if name=='sqrt':return np.sqrt(y)
    if name=='inverse':return 1/y
    if name=='inverse_sqrt':return 1/np.sqrt(y)
    if name=='softlog':return np.log1p(y/scale)
    if name=='saturation':return y/(y+scale)
    if name=='imbalance':return (y-1)/(y+1)
    raise ValueError(name)


def inverse(y,name,scale):
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        if name=='identity':return y
        if name=='log10':return 10.0**y
        if name=='sqrt':return np.where(y>=0,y*y,np.nan)
        if name=='inverse':return np.where(y>0,1/y,np.nan)
        if name=='inverse_sqrt':return np.where(y>0,1/(y*y),np.nan)
        if name=='softlog':return scale*np.expm1(y)
        if name=='saturation':return np.where((y>0)&(y<1),scale*y/(1-y),np.nan)
        if name=='imbalance':return np.where((y>-1)&(y<1),(1+y)/(1-y),np.nan)
    raise ValueError(name)


def supervised_projection(x,y,components):
    xx,xm,xs=base.standardize(x);yy,_,_=base.standardize(y);xr=xx.copy();yr=yy.copy();ws=[];ps=[]
    for _ in range(components):
        cross=xr.T@yr
        if np.linalg.norm(cross)<1e-12:break
        w=np.linalg.svd(cross,full_matrices=False)[0][:,0];t=xr@w;den=float(t@t)
        if den<1e-12:break
        p=xr.T@t/den;q=yr.T@t/den;ws.append(w);ps.append(p);xr-=np.outer(t,p);yr-=np.outer(t,q)
    if not ws:return xm,xs,np.eye(x.shape[1])[:,:1]
    w=np.column_stack(ws);p=np.column_stack(ps)
    return xm,xs,w@np.linalg.pinv(p.T@w)


def kernel(d,factor,median,family):
    value=factor*d/median
    if family=='rbf':return np.exp(-value)
    r=np.sqrt(3*np.maximum(value,0));return (1+r)*np.exp(-r)


def fit(x,y,kind,params):
    if kind.startswith('pls'):
        xm,xs,projection=supervised_projection(x,y,params['components']);projected=(x-xm)/xs@projection
        inner=base.fit_model(projected,y,'rbf' if kind=='pls_rbf' else 'linear',params)
        return {'kind':'projection','xm':xm,'xs':xs,'projection':projection,'inner':inner}
    if kind=='noise_rbf':
        xx,xm,xs=base.standardize(x);_,labels=np.unique(y,axis=0,return_inverse=True);residual=xx.copy()
        for label in np.unique(labels):residual[labels==label]-=xx[labels==label].mean(axis=0)
        covariance=residual.T@residual/max(len(x)-len(np.unique(labels)),1)
        ridge=max(float(np.trace(covariance)/x.shape[1]),1e-8);shrink=params['shrinkage']
        covariance=(1-shrink)*covariance+shrink*ridge*np.eye(x.shape[1]);values,vectors=np.linalg.eigh(covariance)
        projection=(vectors/np.sqrt(np.maximum(values,ridge*1e-6)))@vectors.T
        inner=base.fit_model(xx@projection,y,'rbf',params)
        return {'kind':'projection','xm':xm,'xs':xs,'projection':projection,'inner':inner}
    if kind=='matern':
        xx,xm,xs=base.standardize(x);yy,ym,ys=base.standardize(y);d=base.squared_distances(xx,xx);positive=d[np.triu_indices(len(x),1)];positive=positive[positive>1e-10]
        median=float(np.median(positive)) if len(positive) else 1.0;k=kernel(d,params['gamma_factor'],median,'matern');mean=k.mean(axis=0);grand=float(k.mean())
        weights=np.linalg.solve(k-mean[None,:]-mean[:,None]+grand+params['alpha']*np.eye(len(x)),yy)
        return {'kind':'matern','xm':xm,'xs':xs,'xn':xx,'ym':ym,'ys':ys,'median':median,'params':params,'kernel_mean':mean,'grand':grand,'weights':weights}
    return base.fit_model(x,y,kind,params)


def predict(model,x):
    if model['kind']=='projection':return base.predict(model['inner'],(x-model['xm'])/model['xs']@model['projection'])
    if model['kind']=='matern':
        xx=(x-model['xm'])/model['xs'];k=kernel(base.squared_distances(xx,model['xn']),model['params']['gamma_factor'],model['median'],'matern')
        return (k-k.mean(axis=1,keepdims=True)-model['kernel_mean'][None,:]+model['grand'])@model['weights']*model['ys']+model['ym']
    return base.predict(model,x)


def candidates():
    for kind in ('linear','quadratic'):
        for alpha in (.001,.01,.1,1.,10.,100.):yield kind,{'alpha':alpha}
    for components,alpha in itertools.product((1,2,4,8,16),(.01,1.,10.)):yield 'pcr',{'components':components,'alpha':alpha}
    for kind,alpha,gamma in itertools.product(('rbf','matern'),(.001,.01,.1,1.,10.),(.05,.25,1.,4.)):yield kind,{'alpha':alpha,'gamma_factor':gamma}
    for k in (1,2,3,4,5,7,9):yield 'knn',{'neighbors':k}
    for components,alpha in itertools.product((1,2,3,4,6),(.01,.1,1.)):yield 'pls',{'components':components,'alpha':alpha}
    for components,alpha,gamma in itertools.product((1,2,3,4),(.001,.01,.1),(.25,1.,4.)):yield 'pls_rbf',{'components':components,'alpha':alpha,'gamma_factor':gamma}
    for shrink,alpha,gamma in itertools.product((.1,.5,.9),(.001,.01,.1),(.25,1.,4.)):yield 'noise_rbf',{'shrinkage':shrink,'alpha':alpha,'gamma_factor':gamma}


def partition(task,records,base_config):
    previous=ROOT/base_config['output_root']/task/'random_samples/split.json'
    if previous.is_file():
        split=json.loads(previous.read_text());assert split['train_samples']==[records[i]['sample_id'] for i in split['train_indices']]
        assert split['test_samples']==[records[i]['sample_id'] for i in split['test_indices']]
        return np.asarray(split['train_indices']),np.asarray(split['test_indices'])
    order=np.random.default_rng(base_config['split_seed']).permutation(len(records));cut=int(base_config['train_fraction']*len(records))
    return np.sort(order[:cut]),np.sort(order[cut:])


def regression(task,config,base_config):
    _,records,missing=base.load_samples(task);output=ROOT/config['output_root']/task['name']
    if missing:base.write_json(output/'status.json',{'status':'waiting','missing':missing});return
    x=np.asarray([r['z'] for r in records]);y=np.asarray([r['physics'] for r in records]);groups=np.asarray([r['environment'] for r in records])
    train,test=partition(task['name'],records,base_config);folds=seed_folds(groups[train],config['cv_repeats'],config['cv_folds'],base_config['split_seed'])
    rows=[];best_by_kind={}
    for name in config['transforms'][task['name']]:
        for kind,params in candidates():
            if params.get('components',1)>min(x.shape[1],min(len(a)-1 for a,b in folds)):continue
            errors=[]
            for a,b in folds:
                scale=np.median(y[train[a]],axis=0);target=transform(y[train[a]],name,scale)
                model=fit(x[train[a]],target,kind,params);prediction=inverse(predict(model,x[train[b]]),name,scale)
                relative=np.abs(prediction-y[train[b]])/y[train[b]]
                relative=np.where(np.isfinite(relative),relative,1e6);errors.extend(relative.tolist())
            errors=np.asarray(errors);success=float(np.mean(np.all(errors<=.2,axis=1)));mape=float(errors.mean())
            record={'model':kind,'physical_transform':name,'params':params,'cv_success20_pct':100*success,'cv_mape_pct':100*mape}
            rows.append(record);key=(-success,mape)
            if kind not in best_by_kind or key<best_by_kind[kind][0]:best_by_kind[kind]=(key,record)
        print(f"[transform-complete] task={task['name']} transform={name}",flush=True)
    selected=min(best_by_kind.values(),key=lambda value:value[0])[1]
    evaluated=[]
    for _,choice in best_by_kind.values():
        scale=np.median(y[train],axis=0);model=fit(x[train],transform(y[train],choice['physical_transform'],scale),choice['model'],choice['params'])
        prediction=inverse(predict(model,x[test]),choice['physical_transform'],scale);metrics=base.physical_metrics(y[test],prediction,task['targets'])
        evaluated.append({**choice,'test':metrics})
        if choice==selected:chosen_model=model;chosen_prediction=prediction;chosen_scale=scale;chosen_metrics=metrics
    result={'task':task['name'],'train':len(train),'test':len(test),'selected':selected,'test_metrics':chosen_metrics,
            'selection':'Maximize training-only repeated within-environment/seed CV within-20% accuracy, tie-break by MAPE',
            'scope':'Same fixed random-sample test split; known physical environments may appear in training. Exploratory model development after the first fit.'}
    base.write_json(output/'metrics.json',result);base.write_json(output/'all_method_metrics.json',evaluated)
    base.write_csv(output/'cv_candidates.csv',[{**r,'params':json.dumps(r['params'])} for r in rows])
    base.write_csv(output/'method_comparison.csv',[{k:v for k,v in {**r,'params':json.dumps(r['params']),**r['test']}.items() if k not in ('test','per_target')} for r in evaluated])
    base.write_json(output/'selected_model.json',{'choice':selected,'state':chosen_model,'physical_transform_scale':chosen_scale})
    prediction_rows=[]
    for j,index in enumerate(test):
        row={'sample_id':records[index]['sample_id'],'environment':int(groups[index]),'seed':records[index]['seed']}
        for k,target in enumerate(task['targets']):
            relative=abs(chosen_prediction[j,k]-y[index,k])/y[index,k]
            row.update({f"true_{target['name']}":y[index,k],f"predicted_{target['name']}":chosen_prediction[j,k],f"ape_pct_{target['name']}":100*relative})
        prediction_rows.append(row)
    base.write_csv(output/'test_predictions.csv',prediction_rows)
    base.write_json(output/'split.json',{'train_samples':[records[i]['sample_id'] for i in train],'test_samples':[records[i]['sample_id'] for i in test],'unchanged_from_first_fit':True})
    base.error_figure(output/'relative_error.svg',y[test],chosen_prediction,[records[i] for i in test],task['targets'],task['name']+': improved fit, unchanged test samples')
    base.write_json(output/'status.json',{'status':'complete'})
    print('[regression-result]',json.dumps(base.safe(result)),flush=True)


def light_records(config):
    source=ROOT/config['light_source'];frozen=json.loads((source/'protocol/frozen_inputs.json').read_text());records=[];missing=[]
    for env in frozen['environments']:
        support=frozen['support_rows'][env['local_support_indices'][0]];label=[int(bool(support[k])) for k in ('red_controls_lamp','blue_controls_lamp')]
        for seed in ['original',*config['light_seeds']]:
            if seed=='original':vector=env['original_final_z']
            else:
                p=source/f'seed_{seed}'/f"environment_{env['environment_index']:02d}.json"
                if not p.exists():missing.append(str(p));continue
                result=json.loads(p.read_text())
                if not result.get('complete') or len(result.get('trajectory',[]))!=41:missing.append(str(p));continue
                vector=result['final_z']
            records.append({'sample_id':f"light_switch:env{env['environment_index']}:seed{seed}",'environment':env['environment_index'],'seed':str(seed),'label':label,'z':vector})
    return records,missing


def classifier_fit(x,y,kind,params):
    if kind=='logistic':
        from scipy.optimize import minimize
        xx,xm,xs=base.standardize(x);design=np.column_stack([xx,np.ones(len(x))]);shape=(design.shape[1],y.shape[1]);alpha=params['alpha']
        def objective(flat):
            weights=flat.reshape(shape);scores=design@weights;probability=1/(1+np.exp(-np.clip(scores,-60,60)))
            value=float((np.logaddexp(0,scores)-y*scores).mean())+.5*alpha*float((weights[:-1]**2).sum())/len(x)
            gradient=design.T@(probability-y)/y.size;gradient[:-1]+=alpha*weights[:-1]/len(x)
            return value,gradient.ravel()
        result=minimize(objective,np.zeros(np.prod(shape)),jac=True,method='L-BFGS-B',options={'maxiter':200})
        return {'kind':'logistic','xm':xm,'xs':xs,'weights':result.x.reshape(shape)}
    return base.fit_model(x,y,kind,params)


def classifier_predict(model,x):
    if model['kind']=='logistic':
        xx=(x-model['xm'])/model['xs'];scores=np.column_stack([xx,np.ones(len(x))])@model['weights']
        return 1/(1+np.exp(-np.clip(scores,-60,60)))
    return base.predict(model,x)


def class_metrics(y,scores):
    predicted=(scores>=.5).astype(int);per={}
    for j,name in enumerate(('red_controls_lamp','blue_controls_lamp')):
        truth=y[:,j].astype(int);guess=predicted[:,j];matrix=[[int(((truth==a)&(guess==b)).sum()) for b in (0,1)] for a in (0,1)]
        positive=truth==1;negative=~positive;auc=None
        if positive.any() and negative.any():
            ranks=base.average_ranks(scores[:,j]);auc=float((ranks[positive].sum()-positive.sum()*(positive.sum()+1)/2)/(positive.sum()*negative.sum()))
        per[name]={'accuracy_pct':float(100*np.mean(truth==guess)),'confusion_matrix':matrix,'auc':auc}
    subset=y.sum(axis=1)==1;choice=(scores[:,0]>=scores[:,1]).astype(int);actual=y[:,0].astype(int)
    return {'joint_accuracy_pct':float(100*np.mean(np.all(predicted==y,axis=1))),'mean_bit_accuracy_pct':float(100*np.mean(predicted==y)),
            'red_only_blue_only_test_cases':int(subset.sum()),'red_only_blue_only_accuracy_pct':float(100*np.mean(choice[subset]==actual[subset])) if subset.any() else None,'per_label':per}


def classification(config,base_config):
    records,missing=light_records(config);output=ROOT/config['output_root']/'light_switch'
    if missing:base.write_json(output/'status.json',{'status':'waiting','missing':missing});return
    x=np.asarray([r['z'] for r in records]);y=np.asarray([r['label'] for r in records],dtype=float);groups=np.asarray([r['environment'] for r in records])
    train,test=partition('light_switch',records,base_config);folds=seed_folds(groups[train],config['cv_repeats'],config['cv_folds'],base_config['split_seed']);choices=[]
    grid=[('logistic',{'alpha':a}) for a in (.001,.01,.1,1.,10.,100.)]
    grid += [('rbf',{'alpha':a,'gamma_factor':g}) for a,g in itertools.product((.001,.01,.1,1.),(.25,1.,4.))]
    grid += [('knn',{'neighbors':k}) for k in (1,3,5,7)]
    grid += [('linear',{'alpha':a}) for a in (.001,.01,.1,1.,10.)]
    for kind,params in grid:
        truths=[];scores=[]
        for a,b in folds:
            model=classifier_fit(x[train[a]],y[train[a]],kind,params);truths.extend(y[train[b]]);scores.extend(classifier_predict(model,x[train[b]]))
        metrics=class_metrics(np.asarray(truths),np.asarray(scores));choices.append({'model':kind,'params':params,'cv_joint_accuracy_pct':metrics['joint_accuracy_pct'],'cv_bit_accuracy_pct':metrics['mean_bit_accuracy_pct']})
    selected=max(choices,key=lambda r:(r['cv_joint_accuracy_pct'],r['cv_bit_accuracy_pct']));model=classifier_fit(x[train],y[train],selected['model'],selected['params']);scores=classifier_predict(model,x[test])
    result={'train':len(train),'test':len(test),'selected':selected,'metrics':class_metrics(y[test],scores),'definition':'Two binary heads: red controls lamp / blue controls lamp; all four causal environments retained.'}
    base.write_json(output/'metrics.json',result);base.write_json(output/'selected_model.json',model);base.write_json(output/'cv_candidates.json',choices)
    base.write_csv(output/'test_predictions.csv',[{'sample_id':records[index]['sample_id'],'true_red':y[index,0],'true_blue':y[index,1],'score_red':scores[j,0],'score_blue':scores[j,1],'predicted_red':scores[j,0]>=.5,'predicted_blue':scores[j,1]>=.5} for j,index in enumerate(test)])
    base.write_json(output/'split.json',{'train_samples':[records[i]['sample_id'] for i in train],'test_samples':[records[i]['sample_id'] for i in test]})
    base.write_json(output/'status.json',{'status':'complete'});print('[classification-result]',json.dumps(base.safe(result)),flush=True)


def summary(config):
    root=ROOT/config['output_root'];rows=[]
    for name in (*config['transforms'],'light_switch'):
        p=root/name/'metrics.json'
        if not p.exists():continue
        result=json.loads(p.read_text())
        if name=='light_switch':
            rows.append({'task':name,'train':result['train'],'test':result['test'],'model':result['selected']['model'],'classification_joint_accuracy_pct':result['metrics']['joint_accuracy_pct']});continue
        m=result['test_metrics'];rows.append({'task':name,'train':result['train'],'test':result['test'],'model':result['selected']['model'],'transform':result['selected']['physical_transform'],
               'mape_pct':m['mape_pct'],'success20_pct':m['joint_success20_pct'],'r2':m['mean_target_r2'],'spearman_rho':m['mean_target_spearman']})
    base.write_csv(root/'summary.csv',rows);base.write_json(root/'summary.json',{'rows':rows,'exploratory':True,'selection':'Training-only repeated seed/sample CV; unchanged original test samples','light_metric':'Classification accuracy; R2/Spearman are reported for continuous physical targets.'})
    print(json.dumps(base.safe(rows),indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--config',type=Path,required=True);parser.add_argument('--tasks',nargs='*');args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Use a compute node')
    global np,base
    import numpy as np
    os.chdir(ROOT);spec=importlib.util.spec_from_file_location('fit_base',ROOT/'scripts/evaluation/fit_physics_latent_seeds.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base);base.np=np
    config=yaml.safe_load(args.config.read_text());base_config=yaml.safe_load((ROOT/config['base_config']).read_text())
    for task in base_config['tasks']:
        if task['name'] not in config['transforms'] or (args.tasks and task['name'] not in args.tasks):continue
        regression(task,config,base_config)
    if not args.tasks or 'light_switch' in args.tasks:classification(config,base_config)
    summary(config)


if __name__=='__main__':main()
