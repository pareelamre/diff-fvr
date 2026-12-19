"""CPU-only integrity and directly measured timing contracts for vessels."""
import math
import statistics

ARMS=('spatial-C64','hybrid-SDS-SH80')
CONTROL='spatial-SDS-SH80'
TRIALS={(tier,i) for tier in ('bounded','wide') for i in (1,2)}


def finite(x):
    if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or x<0:
        raise ValueError('Expected finite nonnegative measurement')
    return x


def timing_closure(run):
    pipeline=finite(run['pipeline_s']);wall=finite(run['worker_wall_s'])
    total=sum(finite(v) for v in run['stages'].values())
    if total>pipeline+1e-6 or pipeline>wall+1e-6:
        raise ValueError('Stage times do not fit measured pipeline/process wall')
    return dict(pipeline_s=pipeline,stage_sum_s=total,unattributed_s=pipeline-total,process_overhead_s=wall-pipeline)


def validate_pair(a,b, trials=TRIALS):
    if (a['arm'],b['arm'])!=ARMS:
        raise ValueError('Expected native and hybrid arm order')
    for k in ('subject','gpu_uuid','input_sha256','protocol_sha256','source_archive_sha256','software'):
        if not a.get(k) or a[k]!=b.get(k):raise ValueError('Pair input/source/device differs')
    tables=[]
    success,failed,medians,completed_medians={},{},{},{}
    for r in (a,b):
        timing_closure(r)
        rows=r['rows']; keys=[(x['tier'],x['init_idx']) for x in rows]
        if len(keys)!=len(trials) or set(keys)!=trials:raise ValueError('Incomplete or duplicate trial roster')
        errors=[];nfailed=0
        for x in rows:
            if x['status']=='complete':errors.append(finite(x['final_mtre_mm']))
            elif x['status']=='failed' and x['final_mtre_mm'] is None:nfailed+=1
            else:raise ValueError('Unknown or malformed trial outcome')
        success[r['arm']]=sum(x<2 for x in errors);failed[r['arm']]=nfailed
        completed_medians[r['arm']]=statistics.median(errors) if errors else None
        medians[r['arm']]=statistics.median(errors) if errors and not nfailed else None
        tables.append(dict(zip(keys,rows)))
    for key in trials:
        for k in ('initial_sha256','candidate_recipe_sha256'):
            if tables[0][key][k]!=tables[1][key][k]:raise ValueError('Starting pose/candidate cloud differs')
    eligible=all(n==0 for n in failed.values())
    return dict(subject=a['subject'],n=len(trials),success=success,failed=failed,median_mtre_mm=medians,
                completed_only_median_mtre_mm=completed_medians,timing_eligible=eligible,
                direct_worker_speedup=a['worker_wall_s']/b['worker_wall_s'] if eligible else None)


def validate_control(baseline, hybrid, control):
    if control['arm'] != CONTROL:
        raise ValueError('Expected the matched spatial renderer control')
    primary = validate_pair(baseline, hybrid)
    comparison = validate_pair(baseline, dict(control, arm=ARMS[1]))
    for metric in ('success', 'failed', 'median_mtre_mm', 'completed_only_median_mtre_mm'):
        primary[metric][CONTROL] = comparison[metric][ARMS[1]]
    primary['timing_eligible'] &= comparison['timing_eligible']
    if not primary['timing_eligible']:
        primary['direct_worker_speedup'] = None
    primary['control_worker_speedup'] = (
        control['worker_wall_s'] / hybrid['worker_wall_s'] if primary['timing_eligible'] else None
    )
    return primary
