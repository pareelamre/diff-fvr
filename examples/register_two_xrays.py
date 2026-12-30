"""Register a CT volume to two X-rays, on a small phantom that this script makes itself (no downloads).

    pip install "diff-fvr[registration] @ git+https://github.com/pareelamre/diff-fvr"
    python examples/register_two_xrays.py [--picture result.png]

On a CPU this takes about a minute and 1.5 GB of memory at the small size used here. With your own data, keep the defaults
(search='full', height=256) and run on a CUDA GPU. Conventions: see ``fvr.registration``.
"""
import argparse
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))  # run from a checkout without installing

import torch  # noqa: E402
import torchio as tio  # noqa: E402
from diffdrr.data import read  # noqa: E402
from diffdrr.drr import DRR  # noqa: E402
from diffdrr.pose import RigidTransform, convert  # noqa: E402

from fvr import CameraView, register_two_views  # noqa: E402

SDD, SIZE, DELX = 1020.0, 64, 3.6  # source-to-detector mm, pixels, mm per pixel


def make_phantom(path):
    """A 48^3 CT with 3 mm voxels: air, a soft-tissue body and three bones of different shapes."""
    z, y, x = torch.meshgrid(*[torch.linspace(-1, 1, 48)] * 3, indexing='ij')
    hu = torch.full(z.shape, -1000.0)
    body = (x / .85) ** 2 + (y / .75) ** 2 + (z / .85) ** 2
    hu[body < 1], hu[body < .8] = -790.0, 40.0
    hu[((x - .3) / .18) ** 2 + ((y + .1) / .25) ** 2 + ((z - .2) / .4) ** 2 < 1] = 900.0
    hu[((x + .35) / .3) ** 2 + ((y - .2) / .15) ** 2 + ((z + .3) / .2) ** 2 < 1] = 1400.0
    hu[((x + .1) / .1) ** 2 + ((y + .35) / .1) ** 2 + ((z - .45) / .15) ** 2 < 1] = 1200.0
    affine = torch.diag(torch.tensor([3.0, 3.0, 3.0, 1.0])).numpy()
    affine[:3, 3] = -70.5
    tio.ScalarImage(tensor=hu[None], affine=affine).save(path)


def camera(rz):
    """Camera-to-world matrix of a view 850 mm from the volume centre, turned by ``rz`` radians."""
    return convert(torch.tensor([[rz, 0.0, 0.0]]), torch.tensor([[0.0, 850.0, 0.0]]),
                   parameterization='euler_angles', convention='ZYX').matrix


def save_picture(path, xray, renders):
    """The first X-ray, with the outline of the CT's bones drawn on it for each titled pose."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(3 * len(renders), 3.3), layout='constrained')
    for axis, (title, image) in zip(figure.subplots(1, len(renders)), renders):
        axis.imshow(xray, cmap='gray', interpolation='bicubic')
        axis.contour(image, levels=[.82 * image.max()], colors='#ff7f2a', linewidths=2)
        axis.set_title(title)
        axis.set(xlim=(8, 55), ylim=(55, 8))  # the phantom, without the empty border
        axis.axis('off')
    figure.savefig(path, dpi=130)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--picture', help='also save the start and the result as an image')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        ct = str(Path(folder) / 'phantom.nii.gz')
        make_phantom(ct)
        drr = DRR(read(ct, orientation='AP'), sdd=SDD, height=SIZE, delx=DELX)
        views = []
        for pose in (camera(0.0), camera(1.4)):  # two views about 80 degrees apart
            with torch.no_grad():
                image = drr(RigidTransform(pose))
            views.append(CameraView(image=image, sdd=SDD, delx=DELX, pose=pose[0]))

        truth = views[0].pose
        offset = torch.eye(4)  # the rough starting pose: a few degrees and millimetres off
        offset[:3, :3] = torch.matrix_exp(torch.tensor([[0.0, -0.045, -0.04], [0.045, 0.0, -0.05], [0.04, 0.05, 0.0]]))
        offset[:3, 3] = torch.tensor([4.0, -3.0, 3.0])
        result = register_two_views(ct, views[0], views[1], offset @ truth, search='short', height=48)

    points = torch.cartesian_prod(*[torch.tensor([-20.0, 20.0])] * 3)  # corners of a 40 mm cube at the volume centre
    renders = []
    for name, pose in (('start', offset @ truth), ('result', result.pose)):
        move = pose @ torch.linalg.inv(truth)
        error = (points @ move[:3, :3].T + move[:3, 3] - points).norm(dim=1).mean()
        print(f'{name}: mean target error {error.item():.2f} mm')
        with torch.no_grad():
            renders.append((f'{name.capitalize()}: {error.item():.1f} mm off', drr(RigidTransform(pose[None]))[0, 0].numpy()))
    print(f'final loss {result.loss:.4f}')
    print('seconds per stage', {k: round(v, 1) for k, v in result.seconds.items()})
    if args.picture:
        save_picture(args.picture, views[0].image.squeeze().numpy(), renders)


if __name__ == '__main__':
    main()
