"""Train XVR (https://github.com/eigenvivek/xvr) on one CT with training images rendered by PoU-FVR.

    pip install "diff-fvr[registration] @ git+https://github.com/pareelamre/diff-fvr"
    pip install git+https://github.com/eigenvivek/xvr@e5d135ca1aa3deb8eb4989dbbbd12d8277128b6c
    python examples/train_xvr_fourier_images.py ct.nii.gz output_folder [network.pth warp.nii.gz]

Needs a CUDA GPU (XVR's trainer does). The camera, the pose ranges and the 2000 updates below are the ones the
experiments used for pelvis X-rays (DeepFluoro): change them to match your own C-arm and anatomy. The experiments
continued from XVR's public pelvis network: give its checkpoint and the warp from its template to your CT. Without
them the training starts from an ImageNet network; 2000 updates were not tested there (XVR's default is a million).
"""
import importlib.util
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))  # run from a checkout without installing

PELVIS = dict(sdd=1020.0, height=128, delx=2.1764375,
              alphamin=135.0, alphamax=225.0, betamin=-45.0, betamax=45.0, gammamin=-15.0, gammamax=15.0,
              txmin=-150.0, txmax=150.0, tymin=450.0, tymax=1000.0, tzmin=-150.0, tzmax=150.0)
RECIPE = dict(model_name='resnet34', batch_size=16, n_total_itrs=2000, n_warmup_itrs=10, n_grad_accum_itrs=1, lr=.001,
              weight_geo=.01, p_augmentation=.333, weight_ncc=0.0, geodesic_only=True)  # the pose term only


def main():
    if len(sys.argv) not in (3, 5) or importlib.util.find_spec('xvr') is None:
        print(__doc__)
        return
    from xvr.model.trainer import Trainer

    from fvr import use_fourier_images

    ct, output = sys.argv[1], Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    start = dict(ckptpath=sys.argv[3], warp=sys.argv[4]) if len(sys.argv) == 5 else {}
    trainer = Trainer(volpath=ct, maskpath=None, outpath=str(output), orientation='AP', **PELVIS, **RECIPE, **start)
    use_fourier_images(trainer, ct)
    trainer.train()


if __name__ == '__main__':
    main()
