"""x4 super-resolution of the SAM 3D input frame with Real-ESRGAN (environment: sam3d).

The objects fill 30-70 px of the 640x480 frames, and SAM 3D Objects enlarges the crop around the
mask to 518 px (bicubic). Real-ESRGAN x4plus enlarges the whole frame first, so SAM 3D sees a
sharper crop. The mask and the metric point map are repeated 4x4 (nearest) by the caller; the point
map holds metric camera coordinates, so the size of the mesh does not change.

Model: Real-ESRGAN (https://github.com/xinntao/Real-ESRGAN), weights RealESRGAN_x4plus.pth of its
v0.1.0 release. Copyright (c) 2021, Xintao Wang. BSD 3-Clause License. The weights are not part of
main/; main/setup/setup_sam3d.sh downloads them.

The network below is a modified copy of RRDBNet from BasicSR (https://github.com/XPixelGroup/BasicSR,
basicsr/archs/rrdbnet_arch.py), written out here so that no extra package is needed: x4 only, no
registry and no weight initialization, shorter argument names; the parameter names and shapes are
unchanged.
Copyright 2018-2022 BasicSR Authors. Licensed under the Apache License, Version 2.0; you may not use
this file except in compliance with the License. You may obtain a copy of the License at
http://www.apache.org/licenses/LICENSE-2.0. Unless required by applicable law or agreed to in
writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific
language governing permissions and limitations under the License.

Full license texts: main/THIRD_PARTY_LICENSES.txt.
"""
import numpy as np

SCALE = 4


def _rrdbnet():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RDB(nn.Module):
        def __init__(self, nf=64, gc=32):
            super().__init__()
            self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
            self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
            self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
            self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
            self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x):
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            return self.conv5(torch.cat((x, x1, x2, x3, x4), 1)) * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self, nf=64, gc=32):
            super().__init__()
            self.rdb1, self.rdb2, self.rdb3 = RDB(nf, gc), RDB(nf, gc), RDB(nf, gc)

        def forward(self, x):
            return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x

    class RRDBNet(nn.Module):
        def __init__(self, nf=64, nb=23, gc=32):
            super().__init__()
            self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
            self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
            self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(0.2, inplace=True)

        def forward(self, x):
            feat = self.conv_first(x)
            feat = feat + self.conv_body(self.body(feat))
            feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
            return self.conv_last(self.lrelu(self.conv_hr(feat)))

    return RRDBNet()


def upscale_x4(image, weights):
    """RGB uint8 (H,W,3) -> RGB uint8 (4H,4W,3)."""
    import torch
    net = _rrdbnet()
    state = torch.load(weights, map_location="cpu")
    net.load_state_dict(state.get("params_ema", state.get("params", state)), strict=True)
    net = net.cuda().eval()
    x = torch.from_numpy(np.ascontiguousarray(image)).float().div(255).permute(2, 0, 1)[None].cuda()
    with torch.no_grad():
        y = net(x).clamp(0, 1)
    out = (y[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    del net, x, y
    torch.cuda.empty_cache()
    return out


def repeat_x4(array):
    """Nearest x4 enlargement of the first two axes (mask, point map)."""
    return np.repeat(np.repeat(array, SCALE, 0), SCALE, 1)
