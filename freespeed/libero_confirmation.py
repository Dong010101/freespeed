"""Preregistered paired inference for a fixed, equally weighted task panel."""
import math

import numpy as np
from scipy.optimize import brentq

from freespeed.libero_main import paired_statistics


STATISTICS = dict(bootstrap_resamples=20000, seed=20261120, primary_comparisons=8,
                  family_alpha=.05, margin=.02,
                  success_interval='Bernoulli KL-Chernoff bounds on discordant gain/loss probabilities; union bound alpha/2 per component',
                  speed_interval='task-stratified paired percentile bootstrap; one-sided lower quantile alpha',
                  multiplicity='Bonferroni across 8 candidates; intersection-union of success, speed and throughput per candidate',
                  estimand='equal-weight fixed 40-task panel; uncertainty assumes independent sampled initial states within tasks',
                  selection='No confirmation-set retuning. 1x fallback cannot count as accelerated validation.')


def bernoulli_bound(count, n, tail_alpha):
    """Conservative for independent Bernoulli trials with heterogeneous means.

    Chernoff's bound for their sum is dominated by the binomial with the
    average success probability. Inverting n*KL(observed||mean) avoids
    treating zero discordances as zero uncertainty.
    """
    if not 0 <= count <= n or n <= 0 or not 0 < tail_alpha < 1:
        raise ValueError('invalid count, denominator or tail probability')
    q=count/n;level=-math.log(tail_alpha)/n
    def residual(p):
        if p<=0:return -level if q==0 else math.inf
        if p>=1:return -level if q==1 else math.inf
        kl=(q*math.log(q/p) if q else 0)+((1-q)*math.log((1-q)/(1-p)) if q<1 else 0)
        return kl-level
    lower=0. if count==0 else brentq(residual,0,q)
    upper=1. if count==n else brentq(residual,q,1)
    return lower,upper


def success_bounds(reference,candidate,alpha):
    a=np.asarray(reference,dtype=bool);b=np.asarray(candidate,dtype=bool)
    if a.shape!=b.shape or a.ndim!=1 or not len(a):raise ValueError('matched nonempty outcomes required')
    gains=int(np.sum(~a&b));losses=int(np.sum(a&~b))
    gain=bernoulli_bound(gains,len(a),alpha/2)
    loss=bernoulli_bound(losses,len(a),alpha/2)
    return dict(gains=gains,losses=losses,lower=gain[0]-loss[1],upper=gain[1]-loss[0],
                alpha_one_sided=alpha,method=STATISTICS['success_interval'])


def paired_inference(reference,candidate,final=False,seed=20261120):
    stats=paired_statistics(reference,candidate,bootstrap=0)
    den=stats['reference_successes_per_1000_control_steps']
    stats['throughput_ratio']=stats['successes_per_1000_control_steps']/den if den else None
    if not final:return stats
    a=np.array([[r['success'],r['steps']] for r in reference],float)
    b=np.array([[r['success'],r['steps']] for r in candidate],float)
    strata={}
    for index,row in enumerate(reference):strata.setdefault((row['suite'],row['task_id']),[]).append(index)
    rng=np.random.default_rng(seed);speeds=[];throughputs=[]
    for start in range(0,20000,200):
        take=np.concatenate([rng.choice(ids,(200,len(ids)),replace=True) for ids in strata.values()],axis=1)
        aa=a[take];bb=b[take];joint=(aa[:,:,0]==1)&(bb[:,:,0]==1)
        speed_den=(bb[:,:,1]*joint).sum(1);speed_num=(aa[:,:,1]*joint).sum(1)
        # A sample without an estimable ratio supplies no evidence for speedup.
        speeds.extend(np.divide(speed_num,speed_den,out=np.zeros(200),where=speed_den>0))
        tp_den=aa[:,:,0].sum(1)*bb[:,:,1].sum(1)
        tp_num=bb[:,:,0].sum(1)*aa[:,:,1].sum(1)
        throughputs.extend(np.divide(tp_num,tp_den,out=np.zeros(200),where=tp_den>0))
    for name,alpha in [('uncorrected',.05),('adjusted',.05/8)]:
        success=success_bounds(a[:,0],b[:,0],alpha)
        speed=np.quantile(speeds,[alpha,1-alpha]).tolist()
        throughput=np.quantile(throughputs,[alpha,1-alpha]).tolist()
        passed=(success['lower']>=-.02 and speed[0]>1 and throughput[0]>1)
        contradicted=(success['upper']<-.02 or speed[1]<=1 or throughput[1]<=1)
        stats[name]=dict(success=success,speed=dict(lower=speed[0],upper=speed[1]),
                        throughput=dict(lower=throughput[0],upper=throughput[1]),
                        decision='passed' if passed else 'not_met' if contradicted else 'insufficient_evidence',
                        strict_zero_loss=success['lower']>=0,alpha_one_sided=alpha)
    stats['bootstrap_resamples']=20000
    stats['unestimable_speed_resamples']=int(sum(x==0 for x in speeds))
    two_sided=success_bounds(a[:,0],b[:,0],.025)
    stats['success_difference_ci95']=[two_sided['lower'],two_sided['upper']]
    stats['paired_speedup_ci95']=np.quantile(speeds,[.025,.975]).tolist()
    stats['throughput_ratio_ci95']=np.quantile(throughputs,[.025,.975]).tolist()
    return stats


def select_paper_candidates(comparisons,conditions):
    rows={r['condition']:r for r in comparisons if r['suite']=='pooled' and r['matched_decoder']}
    selected=[]
    for group in ('zero_delay','paper_delay'):
        for family,decoder in [('pts_k','stochastic_10_step'),('pts','zero_noise_one_step')]:
            options=[c for c in conditions if c['controller_group']==group and c['method']=='pts' and c['decoder']==decoder]
            eligible=[c for c in options if c['name'] in rows and rows[c['name']]['success_difference']>=-.02-1e-12
                      and rows[c['name']]['throughput_ratio'] is not None and rows[c['name']]['throughput_ratio']>=1
                      and rows[c['name']]['paired_speedup'] is not None]
            if eligible:
                fastest=max(rows[c['name']]['paired_speedup'] for c in eligible)
                shortlist=[c for c in eligible if rows[c['name']]['paired_speedup']>=fastest/1.02]
                chosen=min(shortlist,key=lambda c:(c['rate'],-rows[c['name']]['throughput_ratio']))
            else:
                chosen=next(c for c in conditions if c['name']==f'{group}__'+('async_1x' if family=='pts_k' else 'async_one_step_1x'))
            selected.append(dict(group=group,family=family,condition=chosen,
                                 accelerated_candidate_found=bool(eligible),eligible=[c['name'] for c in eligible]))
    return selected


def extension_triggers(comparisons,groups):
    rows={r['condition']:r for r in comparisons if r['suite']=='pooled' and r['matched_decoder']}
    result=[]
    for group in groups:
        evidence=[]
        for family in ('pts_k','pts'):
            hi=rows[f'{group}__{family}_3x'];lo=rows[f'{group}__{family}_2.5x']
            gain=hi['paired_speedup']/lo['paired_speedup']-1 if hi['paired_speedup'] and lo['paired_speedup'] else None
            triggered=(hi['success_difference']>=-.02-1e-12 and hi['throughput_ratio'] is not None and
                       lo['throughput_ratio'] is not None and hi['throughput_ratio']>=max(1,lo['throughput_ratio'])
                       and gain is not None and gain>=.03-1e-12)
            evidence.append(dict(family=family,triggered=triggered,speed_gain=gain,
                                 success_difference=hi['success_difference'],throughput_ratio=hi['throughput_ratio']))
        result.append(dict(group=group,triggered=any(e['triggered'] for e in evidence),evidence=evidence))
    return result
