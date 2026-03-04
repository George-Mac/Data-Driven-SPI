import torch
from model import create_spi_model

ckpt_path = "checkpoints_learn_pattern_randinit/best_model.pth"
ckpt = torch.load(ckpt_path, map_location="cpu")
args = ckpt.get("args", {})

m0 = create_spi_model(
    img_size=args.get("img_size",128),
    n_measurements=args.get("n_measurements",2048),
    pattern_type=args.get("pattern_type","random"),
    learnable_patterns=True
)
p0 = m0.encoder.patterns.detach().clone()


m1 = create_spi_model(
    img_size=args.get("img_size",128),
    n_measurements=args.get("n_measurements",2048),
    pattern_type=args.get("pattern_type","random"),
    learnable_patterns=True
)
m1.load_state_dict(ckpt["generator_state_dict"])
p1 = m1.encoder.patterns.detach()

diff = (p0 - p1).abs()
print("mean abs diff:", diff.mean().item())
print("max abs diff:", diff.max().item())

flip = ((p0.sign() != p1.sign()).float().mean().item())
print("sign flip ratio:", flip)