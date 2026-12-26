from core import load, torch

m = load("23")
with open("24.bin", "wb") as out, torch.no_grad():
    out.write(b"RIM24F32")
    for i in range(0, 24, 3):
        c = torch.nn.utils.fusion.fuse_conv_bn_eval(m[i], m[i + 1])
        c.weight.permute(2, 3, 1, 0).contiguous().numpy().tofile(out)
        c.bias.numpy().tofile(out)
    m[-1].weight.numpy().tofile(out)
    m[-1].bias.numpy().tofile(out)
