"""numpy float32 replica of XVR's Pose round trip (diffdrr 0.6.1 ZXY Euler + xyz = R^T t), on saved exp64 starts.

Usage: roundtrip64np.py <trials.jsonl> [...]. Per start: max |diff| over rotation and translation entries, the exp43 guard
(np.allclose atol=1e-4, rtol=1e-5, i.e. torch.allclose semantics), the translation error norm in mm and the start's |t|.
"""
import json
import sys

import numpy as np

f32 = np.float32


def axis(letter, a):
    c, s, one, zero = np.cos(a), np.sin(a), f32(1), f32(0)
    return np.array({'X': [[one, zero, zero], [zero, c, -s], [zero, s, c]],
                     'Y': [[c, zero, s], [zero, one, zero], [-s, zero, c]],
                     'Z': [[c, -s, zero], [s, c, zero], [zero, zero, one]]}[letter], dtype=f32)


def roundtrip(m):
    m = np.asarray(m, dtype=f32)
    R, t = m[:3, :3], m[:3, 3]
    z, x, y = np.arctan2(-R[0, 1], R[1, 1]), np.arcsin(R[2, 1]), np.arctan2(-R[2, 0], R[2, 2])  # matrix_to_euler_angles ZXY
    xyz = (-(-(R.T @ t))).astype(f32)  # convert(): translation = -inverse().translation
    R2 = (axis('Z', z) @ axis('X', x)) @ axis('Y', y)
    back = np.eye(4, dtype=f32)
    back[:3, :3], back[:3, 3] = R2, R2 @ xyz
    ok = bool(np.all(np.abs(m - back) <= 1e-4 + 1e-5 * np.abs(back)))
    return float(np.abs(R - R2).max()), float(np.abs(t - back[:3, 3]).max()), ok, float(np.linalg.norm(t - back[:3, 3])), \
        float(np.linalg.norm(t)), np.degrees([z, x, y])


fails = total = 0
for path in sys.argv[1:]:
    for line in open(path, encoding='utf-8'):
        row = json.loads(line)
        for key in ('initial_pose', 'search_pose'):
            if key in row:
                rot, tra, ok, tnorm, tlen, ang = roundtrip(row[key])
                total += 1
                fails += not ok
                print(f"{row['subject']} {row['view']} {row['initializer']:8s} {row['method']:16s} {key:12s} rot={rot:.1e} "
                      f"trans={tra:.1e} |dt|={tnorm:.1e}mm |t|={tlen:.0f}mm guard={'pass' if ok else 'FAIL'} "
                      f"zxy={np.round(ang, 1).tolist()}")
print(f'guard failures: {fails}/{total}')
