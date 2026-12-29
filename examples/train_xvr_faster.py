"""Train XVR (https://github.com/eigenvivek/xvr) on one CT with training images rendered by PoU-FVR.

    pip install "diff-fvr[registration]"
    pip install git+https://github.com/eigenvivek/xvr@e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c
    python examples/train_xvr_faster.py ct.nii.gz output_folder

Needs a CUDA GPU (XVR's trainer does). The camera and pose ranges below are the ones the experiments used
for pelvis X-rays (DeepFluoro): change them to match your own C-arm and anatomy.
"""
import importlib.util
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))  # run from a checkout without installing

PELVIS = dict(sdd=1020.0, height=128, delx=2.1764375,
              alphamin=135.0, alphamax=225.0, betamin=-45.0, betamax=45.0, gammamin=-15.0, gammamax=15.0,
              txmin=-150.0, txmax=150.0, tymin=450.0, tymax=1000.0, tzmin=-150.0, tzmax=150.0)


def main():
    if len(sys.argv) != 3 or importlib.util.find_spec('xvr') is None:
        print(__doc__)
        return
    from xvr.model.trainer import Trainer

    from fvr import use_fourier_images

    ct, output = sys.argv[1], Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(volpath=ct, maskpath=None, outpath=str(output), orientation='AP',
                      weight_ncc=0.0, geodesic_only=True,  # train on the pose term only
                      **PELVIS)
    use_fourier_images(trainer, ct)
    trainer.train()


if __name__ == '__main__':
    main()
