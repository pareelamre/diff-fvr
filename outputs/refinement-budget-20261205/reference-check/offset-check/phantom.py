"""Which of the 27 half-voxel offsets does the alignment step pick, when the true one is zero by construction?"""
import sys, itertools, numpy as np, torch, torchio as tio
sys.path.insert(0, '.')
from diffdrr.data import read
from diffdrr.drr import DRR
from diffdrr.pose import convert
from nanodrr.camera import make_k_inv
from nanodrr.data import Subject
from nanodrr.drr import DRR as Nano
from src.fvr._pose_search import C_CAM_NANO_TO_DIFF as C, _ncc_2d
def ct(shape, bone):
    g = torch.meshgrid(*[torch.linspace(-1, 1, n) for n in shape], indexing='ij'); r = lambda c, w: sum(((a - b) / s) ** 2 for a, b, s in zip(g, c, w))
    v = torch.full(shape, -1000.); v[r((0, 0, 0), (.9, .85, 2)) < 1] = 40.
    for c, w in (((-.45, .1, -.2), (.2, .3, .5)), ((.45, .1, -.2), (.2, .3, .5)), ((0, .5, .1), (.15, .2, .8)), ((.3, -.2, .5), (.12, .12, .2))): v[r(c, w) < 1] = bone
    a = np.diag([2., 2., 2., 1.]); return tio.ScalarImage(tensor=v[None], affine=a)
pose = convert(torch.tensor([[0., 0., 0.], [0., 0., .6]]), torch.tensor([[0., 850., 0.]] * 2), parameterization='euler_angles', convention='ZYX')
off = torch.tensor(list(itertools.product((-.5, 0., .5), repeat=3)))
for shape in ((100, 50, 86), (99, 49, 85)):
    image = ct(shape, 700.); s = read(image, orientation='AP'); H = 64
    with torch.no_grad():
        ref = DRR(s, sdd=1020., height=H, delx=4.)(pose)
        for name in ('same density', 'own density'):
            n = Subject.from_images(image if name == 'own density' else tio.ScalarImage(tensor=s.density.data, affine=image.affine), convert_to_mu=name == 'own density')
            nano = Nano(k_inv=make_k_inv(sdd=1020., delx=4., dely=4., x0=0., y0=0., height=H, width=H), sdd=torch.tensor([1020.]), height=H, width=H)
            score = []
            for o in off:
                rt = torch.eye(4)[None].repeat(2, 1, 1); rt[:, :3, :3] = pose.matrix[:, :3, :3] @ C; rt[:, :3, 3] = pose.matrix[:, :3, 3] + n.isocenter + 2 * o
                im = nano(n, rt, n_samples=300, backend='torch'); score.append(.5 * sum(_ncc_2d(im[i], ref[i]) for i in (0, 1)))
            score = torch.tensor(score); best = int(score.argmax()); print(shape, name, 'picked offset (voxels)', off[best].tolist(), 'NCC %.5f, at zero %.5f' % (score[best], score[13]))
