"""Detached Fourier input augmentation; native training supervision is unchanged."""
import torch


class FourierInputAugmentation:
    def __init__(self, original, renderer, *, enabled):
        self.original=original;self.renderer=renderer;self.enabled=enabled
        self.matrix=None;self.keep=None;self.step=0;self.selected=0;self.selected_kept=0;self.last_output=None

    def record(self, matrix, keep=None):
        if not self.enabled:return
        if self.matrix is not None:raise ValueError('Previous Fourier input pose record was not consumed')
        self.matrix=matrix.detach();self.keep=keep

    def __call__(self, image):
        if not self.enabled:
            self.last_output=self.original(image);return self.last_output
        if self.matrix is None or self.matrix.shape[0]!=len(image):
            raise ValueError('Fourier input requires the corresponding native target poses')
        with torch.no_grad():
            selected=torch.arange(len(image),device=image.device)%2==self.step%2
            rendered=self.renderer(self.matrix[selected])
            if rendered.shape!=image[selected].shape or rendered.device!=image.device:
                raise ValueError('Fourier input geometry or device differs from native target')
            visible=torch.ones(int(selected.sum()),device=image.device,dtype=torch.bool) if self.keep is None else self.keep[selected].bool()
            if not torch.isfinite(rendered).all() or ((rendered.flatten(1).std(1)<=1e-8)&visible).any():
                raise ValueError('Nonfinite or empty retained Fourier input; no silent fallback')
            mixed=image.detach().clone();mixed[selected]=rendered.to(image)
            self.selected+=int(selected.sum());self.selected_kept+=int(visible.sum());self.step+=1;self.matrix=None
        self.last_output=self.original(mixed)
        return self.last_output


def require_disjoint(training, validation, atol=1e-5):
    duplicate=torch.isclose(training[:,None],validation[None,:],atol=atol,rtol=0).flatten(2).all(2)
    if duplicate.any():raise ValueError('Training pose overlaps the fixed synthetic validation panel')
