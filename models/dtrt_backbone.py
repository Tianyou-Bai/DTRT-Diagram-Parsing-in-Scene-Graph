"""Swin-T with DynamicViT scoring and training-time RGB reconstruction."""

import re

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import swin_t


class TokenScorer(nn.Module):
    # PredictorLG projections adapted from DynamicViT (MIT, see tools/DynamicViT.LICENSE).
    def __init__(self, dim):
        super().__init__()
        self.in_conv = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU())
        self.out_conv = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.GELU(),
            nn.Linear(dim // 2, dim // 4), nn.GELU(),
            nn.Linear(dim // 4, 2), nn.LogSoftmax(dim=-1))

    def forward(self, features, prior, valid, ratio):
        tokens = features.flatten(1, 2)
        active = prior.flatten(1)
        local, context = self.in_conv(tokens).chunk(2, dim=-1)
        pooled = (context * active[..., None]).sum(1, keepdim=True)
        pooled = pooled / active.sum(1, keepdim=True).clamp(min=1)[..., None]
        logits = self.out_conv(torch.cat((local, pooled.expand_as(local)), dim=-1))
        if ratio == 1:
            return prior, logits.sum() * 0
        rank_score = logits[..., 0]
        order = rank_score.masked_fill(~active.detach().bool(), -float("inf")).argsort(
            dim=-1, descending=True)
        count = (valid.flatten(1).sum(1) * ratio).ceil().long()
        count = torch.minimum(count, active.detach().bool().sum(1))
        hard = torch.zeros_like(active).scatter(
            1, order, (torch.arange(tokens.shape[1], device=tokens.device)[None] < count[:, None]).to(active.dtype))
        budget_loss = logits.sum() * 0
        if self.training:
            probability = logits[..., 0].exp()
            budget_error = (probability * active).sum(1) - count
            budget_loss = (budget_error / active.detach().sum(1).clamp(min=1)).square().mean()
            soft = probability * active
            hard = hard + (soft - soft.detach())
        return hard.reshape_as(prior), budget_loss


def window_partition(x, window):
    b, h, w, c = x.shape
    return (x.reshape(b, h // window, window, w // window, window, c)
            .permute(0, 1, 3, 2, 4, 5).reshape(-1, window * window, c))


def window_reverse(x, batch, height, width, window):
    return (x.reshape(batch, height // window, width // window, window, window, -1)
            .permute(0, 1, 3, 2, 4, 5).reshape(batch, height, width, -1))


def attend(attn, tokens, relative_bias, allowed, policy=None):
    batch, length, channels = tokens.shape
    heads = attn.num_heads
    q, k, v = (attn.qkv(tokens).reshape(batch, length, 3, heads, channels // heads)
               .permute(2, 0, 3, 1, 4).unbind(0))
    scores = (q * (channels // heads) ** -0.5) @ k.transpose(-2, -1)
    scores = (scores + relative_bias).masked_fill(~allowed[:, None], -float("inf"))
    probabilities = scores.softmax(dim=-1)
    if policy is not None:
        gate = policy[:, None, None, :]
        eye = torch.eye(length, device=tokens.device, dtype=torch.bool)
        gate = torch.where(eye, 1.0, gate)
        probabilities = probabilities * gate
        probabilities = probabilities / probabilities.sum(-1, keepdim=True).clamp(min=1e-6)
    mixed = (probabilities.to(v.dtype) @ v).transpose(1, 2).reshape(batch, length, channels)
    return attn.proj(mixed)


def sparse_swin_block(block, x, active, training):
    """Train with differentiable masks. Evaluate with gathered window tokens."""
    b, h, w, _ = x.shape
    attn = block.attn
    win = attn.window_size[0]
    ph, pw = (-h) % win, (-w) % win
    hp, wp = h + ph, w + pw
    sh = attn.shift_size[0] if hp > win else 0
    sw = attn.shift_size[1] if wp > win else 0
    padded = F.pad(x, (0, 0, 0, pw, 0, ph))
    policy = F.pad(active, (0, pw, 0, ph))
    if sh or sw:
        padded = padded.roll((-sh, -sw), (1, 2))
        policy = policy.roll((-sh, -sw), (1, 2))

    tokens = window_partition(padded, win)
    policy = window_partition(policy[..., None], win).squeeze(-1)
    region = torch.zeros((1, hp, wp, 1), dtype=torch.long, device=x.device)
    for i, rows in enumerate((slice(None, -win), slice(-win, -sh), slice(-sh, None))
                             if sh else (slice(None),)):
        for j, cols in enumerate((slice(None, -win), slice(-win, -sw), slice(-sw, None))
                                 if sw else (slice(None),)):
            region[:, rows, cols] = i * 3 + j
    regions = window_partition(region, win).squeeze(-1).repeat(b, 1)
    allowed = regions[:, :, None] == regions[:, None, :]
    bias = attn.get_relative_position_bias()
    if training:
        update = attend(attn, block.norm1(tokens), bias, allowed, policy)
        update = block.stochastic_depth(update)
        updated = tokens + update
        updated = updated + block.stochastic_depth(block.mlp(block.norm2(updated)))
        updated = updated * policy[..., None]
    else:
        # Bucket windows by active count so QKV, attention, and the FFN run on compact sequences.
        counts = policy.bool().sum(-1)
        order = policy.argsort(descending=True, dim=-1)
        updated = torch.zeros_like(tokens)
        lower = 0
        for upper in (1, 4, 8, 16, 24, 36, win * win):
            group = ((counts > lower) & (counts <= upper)).nonzero(as_tuple=True)[0]
            lower = upper
            if not group.numel():
                continue
            indices = order[group, :upper]
            selected = tokens[group[:, None], indices]
            local_allowed = allowed[group[:, None, None], indices[:, :, None], indices[:, None, :]]
            keep = policy[group[:, None], indices].bool()
            eye = torch.eye(upper, device=x.device, dtype=torch.bool)
            local_allowed = (local_allowed & keep[:, None, :]) | eye
            relative = bias[0].permute(1, 2, 0)[indices[:, :, None], indices[:, None, :]]
            selected = selected + attend(attn, block.norm1(selected),
                                         relative.permute(0, 3, 1, 2), local_allowed)
            selected = selected + block.mlp(block.norm2(selected))
            updated[group[:, None], indices] = selected * keep[..., None]

    result = window_reverse(updated, b, hp, wp, win)
    if sh or sw:
        result = result.roll((sh, sw), (1, 2))
    return result[:, :h, :w]


class ImageReconstructor(nn.Module):
    def __init__(self, channels, stride, depth, window=7, dim=128):
        super().__init__()
        self.window = window
        self.stride = stride
        self.project = nn.Linear(channels, dim)
        self.position = nn.Parameter(torch.empty(window * window, dim))
        self.mask_token = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.position, std=0.02)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, 4, dim * 2, batch_first=True), 1)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(dim, 4, dim * 2, batch_first=True), depth)
        self.predict_rgb = nn.Linear(dim, 3 * stride ** 2)

    def forward(self, features, policy, images, padding):
        b, h, w, _ = features.shape
        ws, stride = self.window, self.stride
        dh, dw = (-h) % ws, (-w) % ws
        tokens = window_partition(F.pad(features, (0, 0, 0, dw, 0, dh)), ws)
        gate = window_partition(F.pad(policy, (0, dw, 0, dh))[..., None], ws)
        order = gate.detach().squeeze(-1).argsort(dim=1, descending=True)
        batch = torch.arange(order.shape[0], device=order.device)[:, None]
        gate = gate[batch, order]
        positions = self.position[order]
        latent = self.project(tokens[batch, order]) * gate + self.mask_token * (1 - gate) + positions
        kept_padding = ~gate.detach().squeeze(-1).bool()
        # Give all-empty windows a mask-token memory to keep attention finite.
        kept_padding[:, 0] = False
        max_kept = int((~kept_padding).sum(1).max())
        kept_padding = kept_padding[:, :max_kept]
        context = self.encoder(latent[:, :max_kept], src_key_padding_mask=kept_padding)
        causal = torch.ones((ws ** 2, ws ** 2), device=latent.device, dtype=torch.bool).triu(1)
        decoded = self.decoder(latent, context, tgt_mask=causal, memory_key_padding_mask=kept_padding)
        pred = self.predict_rgb(decoded)[batch, order.argsort(dim=1)]
        pred = window_reverse(pred, b, h + dh, w + dw, ws)[:, :h, :w]
        # Undo ImageNet normalization before comparing RGB in [0, 1].
        mean = images.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = images.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        images = images * std + mean
        pad = (0, w * stride - images.shape[-1], 0, h * stride - images.shape[-2])
        rgb = F.unfold(F.pad(images, pad), stride, stride=stride).transpose(1, 2).reshape_as(pred)
        pixels = F.unfold(F.pad((~padding)[:, None].float(), pad), stride, stride=stride)
        pixels = pixels.transpose(1, 2).reshape(b, h, w, -1)
        error = (pred - rgb).square().reshape(b, h, w, 3, stride ** 2)
        return (error * pixels[..., None, :]).sum() / (3 * pixels.sum()).clamp(min=1)


class DynamicSwinBackbone(nn.Module):
    channels = (96, 192, 384, 768)
    strides = (4, 8, 16, 32)

    def __init__(self, ratios, recon_depth, checkpoint=None, freeze=False):
        super().__init__()
        swin = swin_t(weights=None)
        self.features = swin.features
        self.norm = swin.norm
        self.ratios = ratios
        self.scorers = nn.ModuleList(TokenScorer(dim) for dim in self.channels[1:])
        self.reconstructors = nn.ModuleList(
            ImageReconstructor(dim, stride, recon_depth)
            for dim, stride in zip(self.channels[1:], self.strides[1:])) if recon_depth else None
        if checkpoint:
            self.load_dynamic_swin(checkpoint)
        if freeze:
            self.features.requires_grad_(False)
            self.norm.requires_grad_(False)

    def load_dynamic_swin(self, path):
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(path, map_location="cpu")
        source = state.get("model", state)
        dest = self.state_dict()
        mapped = {}
        for name, value in source.items():
            name = name.removeprefix("module.") if hasattr(name, "removeprefix") else re.sub(r"^module\.", "", name)
            if name.startswith("patch_embed.proj."):
                target = "features.0.0." + name.split(".", 2)[2]
            elif name.startswith("patch_embed.norm."):
                target = "features.0.2." + name.split(".", 2)[2]
            elif name.startswith("norm."):
                target = name
            else:
                match = re.fullmatch(r"layers\.(\d+)\.(blocks\.(\d+)|downsample|score_predictor\.(\d+))\.(.+)", name)
                if not match:
                    continue
                stage, part, block, scorer, suffix = match.groups()
                stage = int(stage)
                if part == "downsample":
                    target = "features.{}.{}".format(2 * stage + 2, suffix)
                elif scorer is not None:
                    if stage != 2 or int(scorer) != 0:
                        continue
                    target = "scorers.1." + suffix
                else:
                    suffix = suffix.replace("mlp.fc1.", "mlp.0.").replace("mlp.fc2.", "mlp.3.")
                    target = "features.{}.{}.{}".format(2 * stage + 1, block, suffix)
            if target in dest and dest[target].shape == value.shape:
                mapped[target] = value
        required = {k for k, _ in self.named_parameters()
                    if k.startswith(("features.", "norm.", "scorers.1."))}
        missing = sorted(required - mapped.keys())
        if missing:
            raise ValueError("Incomplete DynamicSwin-T checkpoint: {}".format(", ".join(missing)))
        self.load_state_dict(mapped, strict=False)
        print("DynamicSwin-T: loaded {} backbone and {} scorer tensors from {}".format(
            sum(not k.startswith("scorers.") for k in mapped),
            sum(k.startswith("scorers.") for k in mapped), path))

    def forward(self, samples):
        images, padding = samples.decompose()
        extra = (0, (-images.shape[-1]) % 32, 0, (-images.shape[-2]) % 32)
        x = self.features[0](F.pad(images, extra))
        valid = F.max_pool2d(F.pad((~padding)[:, None].float(), extra), 4, 4)[:, 0].bool()
        policy = valid.to(x.dtype)
        pyramid, reconstruction, budget = [], [], []
        for stage in range(4):
            if stage:
                x = self.features[stage * 2](x)
                # A merged patch survives if any of its four children survived.
                policy = F.max_pool2d(policy[:, None], 2, 2)[:, 0]
                valid = F.max_pool2d(valid[:, None].float(), 2, 2)[:, 0].bool()
            for block in self.features[stage * 2 + 1]:
                x = sparse_swin_block(block, x, policy, self.training)
            if not stage:
                pyramid.append((x, valid, valid))
                continue
            idx = stage - 1
            policy, loss = self.scorers[idx](x, policy, valid, self.ratios[idx])
            budget.append(loss)
            if self.reconstructors is not None and self.training:
                reconstruction.append(self.reconstructors[idx](x, policy, images, padding))
            level = self.norm(x) if stage == 3 else x
            pyramid.append((level * policy[..., None], policy.detach().bool(), valid))
        losses = {"loss_token_budget": torch.stack(budget).mean()}
        if reconstruction:
            losses["loss_token_recon"] = torch.stack(reconstruction).mean()
        return pyramid, losses
