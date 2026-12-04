"""Fixed-check arithmetic interventions; no old derivative verdict is replaced."""
import json
import math
from pathlib import Path
import torch
from experiments.derivative_resolution import assess
from experiments.fourier_frequency import blur_image
from experiments.learning_protocol import native_image_loss

ARMS=('fp32','loss64','full64')


def arm_types(arm):
    if arm not in ARMS:raise ValueError('Unknown precision arm')
    return (torch.float64 if arm=='full64' else torch.float32,torch.float32 if arm=='fp32' else torch.float64)


def objective(metric,transforms,pred,target,sigma,arm):
    render_dtype,loss_dtype=arm_types(arm)
    if pred.dtype!=render_dtype:raise ValueError('Renderer dtype differs from frozen arm')
    return native_image_loss(metric,transforms,blur_image(pred.to(loss_dtype),sigma),blur_image(target.to(loss_dtype),sigma))


def load_cases(path):
    value=json.loads(Path(path).read_bytes());cases=value['cases']
    if value.get('schema')!='DFVR-NATIVE-PRECISION-FREEZE-1' or value.get('arms')!=list(ARMS) or value.get('source_archive_sha256')!='3401b86a538f9aa10f4dd08b0cf6f14ae2cb1a7fe163a1b4d47e99f9244066d8' or len(cases)!=8 or len({r['id'] for r in cases})!=8:raise ValueError('Frozen precision panel differs')
    expected={'unresolved_fd','unresolved_kink_or_curvature','autograd_mismatch','passed'}
    for ds in ('deepfluoro','femur'):
        rows=[r for r in cases if r['dataset']==ds]
        if len(rows)!=4 or {r['selection_state'] for r in rows}!=expected:raise ValueError('Missing fixed diagnostic stratum')
    for r in cases:
        if r['sigma'] not in (0,2,8) or r['contrast'] not in (1,5,10) or r['base_index'] not in (0,1) or r['range_index'] not in (0,1,2):raise ValueError('Unexpected fixed case')
        for key in ('base_matrix','truth_matrix'):
            m=torch.tensor(r[key]);eye=torch.eye(3)
            if m.shape!=(1,4,4) or not torch.isfinite(m).all() or not torch.allclose(m[0,3],torch.tensor([0.,0.,0.,1.])) or not torch.allclose(m[0,:3,:3].T@m[0,:3,:3],eye,atol=1e-4) or torch.linalg.det(m[0,:3,:3])<=0:raise ValueError('Invalid fixed pose matrix')
        if len(r['target_sha256'])!=64 or any(c not in '0123456789abcdef' for c in r['target_sha256']):raise ValueError('Invalid target digest')
    return cases


def roster(cases):return [dict(case_id=r['id'],arm=a) for r in cases for a in ARMS]


def validate_rows(rows,cases):
    if len(rows)!=3*len(cases) or sorted((r['case_id'],r['arm']) for r in rows)!=sorted((r['case_id'],r['arm']) for r in roster(cases)):raise ValueError('Precision attempt roster differs')
    expected={r['id']:r for r in cases}
    for row in rows:
        if row.get('status')!='complete':raise ValueError('Precision attempt incomplete')
        rd,ld=arm_types(row['arm']);dtype=dict(theta=str(rd),pose=str(rd),prediction=str(rd),objective=str(ld))
        if row.get('dtype_receipt')!=dtype or row.get('dtype_calls')!=99 or row.get('target_sha256')!=expected[row['case_id']]['target_sha256'] or row.get('assessment')!=assess(row['derivatives']) or row['assessment']['state']=='invalid_evidence':raise ValueError('Precision raw/dtype/target evidence differs')
    return True
