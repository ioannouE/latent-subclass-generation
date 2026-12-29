"""Run the official RCG code (external/rcg, LTH14/rcg at 0c4433c: a representation diffusion model, RDM, that samples self-supervised image
embeddings, and a DiT conditioned on the embedding) unmodified in our environment. It pins PyTorch 1.7; `setup` supplies the few modules that
have since been removed. As a script this is the launcher of RCG's main_rdm.py / main_dit.py (scripts/train_rcg.py):
    torchrun ... -m lsgen.methods.gen.rcg <external/rcg> <external/rcg_libs> <encoder arch> <main script> <images per epoch> <arguments of the script>
with two changes to its loop, which assumes ImageNet: an "epoch" is a fixed number of images (the train split repeated), so that one epoch is
one checkpoint, and the FID against ImageNet val after each epoch is skipped."""
import collections.abc
import math
import runpy
import sys
import types
from functools import partial
from pathlib import Path

import torch
import torchvision


OURS = "moco_slot_"  # prefix of an encoder arch that is not RCG's: both its stages pick the weight loader by a substring of the name


def load_ours(name):
    """A frozen encoder of lsgen.features.encoders with the interface RCG expects. It needs the current timm, which is then forgotten, so that
    RCG can import its pinned one."""
    from lsgen.features.encoders import Embedder
    encoder = Embedder(name)
    encoder.forward_features, encoder.head = encoder.forward, torch.nn.Identity()
    for m in [m for m in sys.modules if m.split(".")[0] == "timm"]:
        del sys.modules[m]
    return encoder


def setup(repo, libs, arch):
    """Make RCG importable: its repo and pinned timm 0.3.2 / omegaconf (`libs`) first on the path, stand-ins for removed modules, and
    torch.load of its checkpoints, which hold an argparse Namespace. arch: RCG's own encoder, or `moco_slot_<name>` for one of ours, which is
    registered next to RCG's (it comes with its weights: RCG's loader passes it through)."""
    encoder = load_ours(arch.removeprefix(OURS)) if arch.startswith(OURS) else None
    six = types.ModuleType("torch._six")
    six.inf, six.container_abcs = math.inf, collections.abc
    pl, utilities, distributed = (types.ModuleType(f"pytorch_lightning{s}") for s in ("", ".utilities", ".utilities.distributed"))
    pl.LightningModule, pl.utilities, utilities.distributed = torch.nn.Module, utilities, distributed  # only a base class of unused models
    distributed.rank_zero_only = lambda f: f
    sys.modules |= {m.__name__: m for m in (six, pl, utilities, distributed)}
    torch.load = partial(torch.load, weights_only=False)
    sys.path[:0] = [str(repo), str(libs)]
    if encoder is not None:
        import pretrained_enc.models_pretrained_enc as encoders
        setattr(encoders, arch, lambda proj_dim: encoder)
        encoders.load_pretrained_moco = lambda model, path: model


def repeat_to(samples, n):
    """`samples` repeated and cut to exactly n items (one "epoch")."""
    return (samples * math.ceil(n / len(samples)))[:n]


def load_rdm(config, ckpt):
    """The RDM with its frozen image encoder, by RCG's own loader (GPU, eval mode)."""
    from omegaconf import OmegaConf
    from rdm.util import load_model
    return load_model(OmegaConf.load(config), str(ckpt))


@torch.no_grad()
def sample_embeddings(rdm, labels, steps, eta, batch_size):
    """One embedding per label from the RDM's EMA weights, with RCG's DDIM sampler: (n, d)."""
    from rdm.models.diffusion.ddim import DDIMSampler
    sampler, out, d = DDIMSampler(rdm), [], rdm.model.diffusion_model.in_channels
    with rdm.ema_scope():
        for y in labels.split(batch_size):
            cond = rdm.get_learned_conditioning({"class_label": y})
            out.append(sampler.sample(steps, conditioning=cond, batch_size=len(y), shape=(d, 1, 1), eta=eta, verbose=False)[0].flatten(1))
    return torch.cat(out)


def choose_budget(kid, copies, max_copies, gain=0.1):
    """Index of the checkpoint to use (G-0c rule 2): the earliest one after which KID improves by less than `gain` at the next, or the last one
    before the copy rate exceeds max_copies if that comes first (the first checkpoint if it already does)."""
    for i in range(len(kid)):
        if copies[i] > max_copies:
            return max(i - 1, 0)
        if i + 1 == len(kid) or kid[i + 1] > (1 - gain) * kid[i]:
            return i


def main():
    repo, libs, arch, script, n = Path(sys.argv[1]), *sys.argv[2:5], int(sys.argv[5])
    setup(repo, libs, arch)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True  # as DiT's train.py

    class Epoch(torchvision.datasets.ImageFolder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.samples = repeat_to(self.samples, n)

        def __len__(self):
            return len(self.samples)

    torchvision.datasets.ImageFolder = Epoch
    if script == "main_rdm.py":  # keep one checkpoint per epoch: RCG itself keeps every 25th and overwrites the rest
        import util.misc as misc
        misc.save_model_last = misc.save_model
    else:
        import engine_dit
        engine_dit.gen_img = lambda *args, **kwargs: None
    sys.argv = [script, *sys.argv[6:]]
    runpy.run_path(str(repo / script), run_name="__main__")


if __name__ == "__main__":
    main()
