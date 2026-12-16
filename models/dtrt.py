"""Dynamically Tokenized Relation Transformer, CVPR 2026."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from util import box_ops
from util.misc import NestedTensor, nested_tensor_from_tensor_list
from .dtrt_backbone import DynamicSwinBackbone
from .matcher import build_matcher
from .position_encoding import PositionEmbeddingSine
from .reltr import MLP, PostProcess, SetCriterion


def inverse_sigmoid(x):
    x = x.clamp(1e-5, 1 - 1e-5)
    return (x / (1 - x)).log()


def gather(x, indices):
    return x.gather(1, indices[..., None].expand(-1, -1, x.shape[-1]))


def compact_tokens(tokens, keep):
    count = int(keep.sum(1).max())
    indices = keep.to(tokens.dtype).argsort(dim=1, descending=True)[:, :count]
    return gather(tokens, indices), ~keep.gather(1, indices), indices


def grid_anchors(count):
    width = math.ceil(math.sqrt(count))
    height = math.ceil(count / width)
    ids = torch.arange(count, dtype=torch.float32)
    return torch.stack(((ids % width + 0.5) / width, (ids // width + 0.5) / height,
                        torch.full_like(ids, 0.015), torch.full_like(ids, 0.015)), dim=-1)


class DeformableAttention(nn.Module):
    """Bilinear multi-scale sampling around entity or relation references."""
    def __init__(self, dim, heads, levels, points, base_bias, prior_weight):
        super().__init__()
        self.heads = heads
        self.levels = levels
        self.points = points
        self.prior_weight = prior_weight
        self.offsets = nn.Linear(dim, heads * levels * points * 2)
        self.weights = nn.Linear(dim, heads * levels * points)
        self.output = nn.Linear(dim, dim)
        if prior_weight:
            self.region_projection = nn.Linear(2, 2)
            nn.init.eye_(self.region_projection.weight)
            nn.init.zeros_(self.region_projection.bias)
        nn.init.zeros_(self.offsets.weight)
        nn.init.zeros_(self.weights.weight)
        nn.init.zeros_(self.weights.bias)
        angles = torch.arange(heads, dtype=torch.float32) * (2 * math.pi / heads)
        directions = torch.stack((angles.cos(), angles.sin()), -1)
        directions /= directions.abs().amax(dim=-1, keepdim=True)
        rings = directions[:, None, None] * torch.arange(1, points + 1)[None, None, :, None]
        with torch.no_grad():
            self.offsets.bias.copy_((rings * base_bias).expand(-1, levels, -1, -1).flatten())

    def forward(self, query, boxes, spatial):
        b, nq, dim = query.shape
        heads, levels, points = self.heads, self.levels, self.points
        offsets = self.offsets(query).reshape(b, nq, heads, levels, points, 2)
        weights = self.weights(query).reshape(b, nq, heads, levels * points).softmax(-1)
        weights = weights.reshape(b, nq, heads, levels, points)
        role_center = boxes[..., :2]
        center = role_center
        if self.prior_weight:
            subject, obj = role_center.chunk(2, dim=1)
            midpoint = self.region_projection((subject + obj) * 0.5)
            midpoint_bias = torch.cat((midpoint - subject, midpoint - obj), dim=1)
            center = role_center + self.prior_weight * midpoint_bias
        mixed = query.new_zeros((b, nq, heads, dim // heads))
        for level_idx, (level, keep, valid_extent) in enumerate(spatial):
            h, w = level.shape[1:3]
            coordinates = center[:, :, None, None] * valid_extent[:, None, None, None]
            coordinates = coordinates + offsets[:, :, :, level_idx] / query.new_tensor((w, h))
            grid = coordinates.permute(0, 2, 1, 3, 4).reshape(b * heads, nq, points, 2) * 2 - 1
            value = level * keep[..., None]
            value = value.reshape(b, h, w, heads, -1).permute(0, 3, 4, 1, 2)
            value = value.reshape(b * heads, dim // heads, h, w)
            sampled = F.grid_sample(value, grid, align_corners=False, padding_mode="zeros")
            sampled = sampled.reshape(b, heads, dim // heads, nq, points).permute(0, 3, 1, 4, 2)
            mixed = mixed + (sampled * weights[:, :, :, level_idx, :, None]).sum(3)
        return self.output(mixed.reshape(b, nq, dim))


class EntityLayer(nn.Module):
    def __init__(self, args, levels):
        super().__init__()
        dim = args.hidden_dim
        self.self_attn = nn.MultiheadAttention(dim, args.nheads, args.dropout, batch_first=True)
        self.visual = DeformableAttention(dim, args.nheads, levels, args.dtrt_sampling_points, 0.8, 0)
        self.ffn = nn.Sequential(nn.Linear(dim, args.dim_feedforward), nn.GELU(),
                                 nn.Dropout(args.dropout), nn.Linear(args.dim_feedforward, dim))
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(3))
        self.dropout = nn.Dropout(args.dropout)

    def forward(self, hidden, position, refs, spatial, mask, padding):
        query = hidden + position
        attended = self.self_attn(query, query, hidden, attn_mask=mask,
                                  key_padding_mask=padding, need_weights=False)[0]
        hidden = self.norms[0](hidden + self.dropout(attended))
        visual = self.visual(hidden + position, refs, spatial)
        hidden = self.norms[1](hidden + self.dropout(visual))
        return self.norms[2](hidden + self.dropout(self.ffn(hidden)))


class TripletLayer(nn.Module):
    def __init__(self, args, levels):
        super().__init__()
        dim = args.hidden_dim
        self.coupled = nn.MultiheadAttention(dim, args.nheads, args.dropout, batch_first=True)
        self.visual = DeformableAttention(dim, args.nheads, levels, args.dtrt_sampling_points,
                                          args.dtrt_sample_bias, args.dtrt_region_weight)
        self.subject_entity = nn.MultiheadAttention(dim, args.nheads, args.dropout, batch_first=True)
        self.object_entity = nn.MultiheadAttention(dim, args.nheads, args.dropout, batch_first=True)
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(4))
        self.ffn = nn.Sequential(nn.Linear(dim, args.dim_feedforward), nn.GELU(),
                                 nn.Dropout(args.dropout), nn.Linear(args.dim_feedforward, dim))
        self.dropout = nn.Dropout(args.dropout)

    def forward(self, roles, semantic, predicate, entity, entity_padding, boxes, spatial):
        # CSA works on coupled subject and object queries in a single sequence.
        roles = self.norms[0](roles + self.dropout(self.coupled(
            roles + semantic, roles + semantic, roles, need_weights=False)[0]))
        roles = self.norms[1](roles + self.dropout(self.visual(roles, boxes, spatial)))
        subject, obj = roles.chunk(2, dim=1)
        subject_hint = self.subject_entity(subject + predicate, entity, entity,
                                           key_padding_mask=entity_padding, need_weights=False)[0]
        obj_hint = self.object_entity(obj + predicate, entity, entity,
                                     key_padding_mask=entity_padding, need_weights=False)[0]
        roles = self.norms[2](roles + self.dropout(torch.cat((subject_hint, obj_hint), dim=1)))
        return self.norms[3](roles + self.dropout(self.ffn(roles)))


class DTRT(nn.Module):
    def __init__(self, args, num_classes, num_rel_classes):
        super().__init__()
        self.args = args
        self.no_object = num_classes
        self.backbone = DynamicSwinBackbone(args.dtrt_keep_ratios, args.dtrt_recon_layers,
                                            args.dynamic_swin_weights, args.lr_backbone == 0)
        dim = args.hidden_dim
        levels = len(self.backbone.channels)
        self.input_proj = nn.ModuleList(nn.Linear(c, dim) for c in self.backbone.channels)
        self.level_embed = nn.Parameter(torch.zeros(levels, dim))
        self.position = PositionEmbeddingSine(dim // 2, normalize=True)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            dim, args.nheads, args.dim_feedforward, args.dropout, batch_first=True), args.enc_layers)
        self.entity_layers = nn.ModuleList(EntityLayer(args, levels) for _ in range(args.dec_layers))
        self.triplet_layers = nn.ModuleList(TripletLayer(args, levels) for _ in range(args.dtrt_triplet_layers))
        self.entity_embed = nn.Embedding(args.num_entities, dim)
        self.entity_anchors = nn.Parameter(inverse_sigmoid(grid_anchors(args.num_entities)))
        self.triplet_anchors = nn.Parameter(inverse_sigmoid(grid_anchors(args.num_triplets)))
        self.entity_position = nn.Sequential(nn.Linear(4, dim), nn.GELU(), nn.Linear(dim, dim))
        self.mqs = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.mqs_norm = nn.LayerNorm(dim)
        self.proposal_head = nn.Linear(dim, num_classes + 1)
        self.proposal_box = MLP(dim, dim, 4, 3)
        self.entity_class_embed = nn.Linear(dim, num_classes + 1)
        self.entity_bbox_embed = MLP(dim, dim, 4, 3)
        self.triplet_embed = nn.Embedding(args.num_triplets, dim * 2)
        self.role_embed = nn.Parameter(torch.zeros(2, dim))
        self.class_embedding = nn.Embedding(num_classes + 1, dim)
        self.predicate_embedding = nn.Embedding(num_rel_classes + 1, dim)
        self.sub_class_embed = nn.Linear(dim, num_classes + 1)
        self.obj_class_embed = nn.Linear(dim, num_classes + 1)
        self.sub_bbox_embed = MLP(dim, dim, 4, 3)
        self.obj_bbox_embed = MLP(dim, dim, 4, 3)
        self.rel_class_embed = MLP(dim * 2, dim, num_rel_classes + 1, 2)
        for head in (self.proposal_box, self.entity_bbox_embed, self.sub_bbox_embed, self.obj_bbox_embed):
            nn.init.zeros_(head.layers[-1].weight)
            nn.init.zeros_(head.layers[-1].bias)
        self.register_buffer("triplet_priors", torch.zeros((args.num_triplets, 3), dtype=torch.long))
        self.register_buffer("prior_slots", torch.zeros(args.num_triplets, dtype=torch.bool))

    @torch.no_grad()
    def set_triplet_priors(self, triplets):
        n = min(len(triplets), len(self.triplet_priors))
        self.prior_slots.zero_()
        if n:
            self.triplet_priors[:n] = self.triplet_priors.new_tensor(triplets[:n])
            self.prior_slots[:n] = True

    def spatial_features(self, samples):
        levels, losses = self.backbone(samples)
        spatial = []
        for projection, level_embed, stride, (x, keep, _) in zip(
                self.input_proj, self.level_embed, self.backbone.strides, levels):
            h, w = keep.shape[-2:]
            image_valid = ~samples.mask
            extent = torch.stack((image_valid.any(1).sum(1) / (w * stride),
                                  image_valid.any(2).sum(1) / (h * stride)), -1)
            projected = (projection(x) + level_embed) * keep[..., None]
            spatial.append((projected, keep, extent))
        x, keep, extent = spatial[-1]
        valid = levels[-1][2]
        pos = self.position(NestedTensor(x.permute(0, 3, 1, 2), ~valid)).permute(0, 2, 3, 1)
        memory, padding, indices = compact_tokens((x + pos).flatten(1, 2), keep.flatten(1))
        memory = self.encoder(memory, src_key_padding_mask=padding)
        memory = memory.masked_fill(padding[..., None], 0)
        dense = x.new_zeros((x.shape[0], keep.shape[1] * keep.shape[2], x.shape[-1]))
        dense = dense.scatter(1, indices[..., None].expand_as(memory), memory)
        spatial[-1] = (dense.reshape_as(x), keep, extent)
        return spatial, losses

    def mixed_queries(self, spatial):
        memory, anchors, padding = [], [], []
        for features, keep, extent in spatial:
            b, h, w, dim = features.shape
            y, x = torch.meshgrid(torch.arange(h, device=features.device, dtype=features.dtype),
                                  torch.arange(w, device=features.device, dtype=features.dtype),
                                  indexing="ij")
            grid = torch.stack(((x + 0.5) / w, (y + 0.5) / h), -1).reshape(1, h * w, 2)
            centers = (grid / extent[:, None]).clamp(1e-5, 1 - 1e-5)
            wh = (features.new_tensor([2 / w, 2 / h]) / extent[:, None]).expand_as(centers)
            anchors.append(torch.cat((centers, wh.clamp(max=0.95)), -1))
            memory.append(features.flatten(1, 2))
            padding.append(~keep.flatten(1))
        memory, anchors, padding = (torch.cat(parts, 1) for parts in (memory, anchors, padding))
        b, n, _ = memory.shape
        queries = self.entity_embed.weight[None].expand(b, -1, -1)
        logits = self.proposal_head(memory)
        delta = self.proposal_box(memory)
        center = (anchors[..., :2] + delta[..., :2].tanh() * anchors[..., 2:]).clamp(1e-5, 1 - 1e-5)
        size = (anchors[..., 2:] * delta[..., 2:].clamp(-4, 4).exp()).clamp(1e-5, 1 - 1e-5)
        boxes = torch.cat((center, size), -1)
        score = logits.softmax(-1)[..., :-1].amax(-1).masked_fill(padding, -float("inf"))
        count = min(n, self.args.num_entities * 3 // 4)
        indices = score.topk(count, dim=1).indices
        real = ~padding.gather(1, indices)
        selected = self.mqs(gather(memory, indices))
        learned = queries[:, :count]
        selected = torch.where(real[..., None], selected, learned)
        content = self.mqs_norm(torch.cat((selected, queries[:, count:]), dim=1))
        learned_refs = self.entity_anchors.sigmoid()[None].expand(b, -1, -1)
        selected_refs = torch.where(real[..., None], gather(boxes, indices).detach(), learned_refs[:, :count])
        references = torch.cat((selected_refs, learned_refs[:, count:]), dim=1)
        if self.training:
            order = torch.randperm(self.args.num_entities, device=memory.device)
            content, references = content[:, order], references[:, order]
        proposals = {"pred_logits": logits, "pred_boxes": boxes, "padding": padding, "anchors": anchors}
        return content, references, proposals

    def denoising_queries(self, targets, query):
        if not (self.training and targets is not None and self.args.dtrt_dn_groups):
            return None
        max_gt = max(max(len(t["labels"]) for t in targets), 1)
        groups = self.args.dtrt_dn_groups
        n = 2 * max_gt * groups
        labels = torch.full((len(targets), n), self.no_object, dtype=torch.long, device=query.device)
        clean_labels = labels.clone()
        boxes = query.new_full((len(targets), n, 4), 0.5)
        clean_boxes = boxes.clone()
        positive = torch.zeros_like(labels, dtype=torch.bool)
        valid = positive.clone()
        for batch, target in enumerate(targets):
            k = len(target["labels"])
            if not k:
                continue
            cls = target["labels"]
            gt = target["boxes"]
            for group in range(groups):
                start = 2 * max_gt * group
                pos = slice(start, start + k)
                neg = slice(start + max_gt, start + max_gt + k)
                labels[batch, pos] = cls
                wrong = (cls + torch.randint(1, self.no_object, cls.shape, device=cls.device)) % self.no_object
                labels[batch, neg] = wrong
                # Noise follows box size, so a positive anchor stays near a small object.
                scale = gt[:, 2:].repeat(1, 2)
                boxes[batch, pos] = (gt + torch.randn_like(gt) * scale * self.args.dtrt_sigma_small).clamp(1e-5, 1 - 1e-5)
                direction = torch.randn_like(gt)
                strong = direction.sign() * (1 + direction.abs()) * self.args.dtrt_sigma_large
                boxes[batch, neg] = (gt + strong * scale).clamp(1e-5, 1 - 1e-5)
                clean_labels[batch, pos] = cls
                clean_boxes[batch, pos] = gt
                positive[batch, pos] = True
                valid[batch, pos] = True
                valid[batch, neg] = True
        mask = torch.zeros((n + query.shape[1],) * 2, device=query.device, dtype=torch.bool)
        mask[n:, :n] = True
        mask[:n, n:] = True
        block = torch.arange(n, device=query.device) // (2 * max_gt)
        mask[:n, :n] = block[:, None] != block[None, :]
        return self.class_embedding(labels), boxes, mask, clean_labels, clean_boxes, positive, valid

    def forward(self, samples, targets=None):
        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)
        spatial, losses = self.spatial_features(samples)
        entities, refs, proposals = self.mixed_queries(spatial)
        entity_padding = None
        if self.args.dtrt_sgcls and not self.training and targets is not None:
            # Condition on ground-truth boxes. Labels are predicted by the entity decoder.
            n = max(1, max(len(t["boxes"]) for t in targets))
            ids = torch.arange(n, device=entities.device) % self.args.num_entities
            entities = self.entity_embed(ids)[None].expand(len(targets), -1, -1)
            refs = entities.new_full((len(targets), n, 4), 0.5)
            entity_padding = torch.ones((len(targets), n), dtype=torch.bool, device=entities.device)
            for batch, target in enumerate(targets):
                k = len(target["boxes"])
                refs[batch, :k] = target["boxes"]
                entity_padding[batch, :max(1, k)] = False
        dn = self.denoising_queries(targets, entities)
        prefix, attn_mask = 0, None
        if dn is not None:
            queries, dn_refs, attn_mask, labels, clean_boxes, positive, valid = dn
            prefix = queries.shape[1]
            entities = torch.cat((queries, entities), dim=1)
            refs = torch.cat((dn_refs, refs), dim=1)

        entity_outputs, dn_outputs = [], []
        for layer in self.entity_layers:
            hidden = layer(entities, self.entity_position(refs), refs, spatial, attn_mask, entity_padding)
            logits = self.entity_class_embed(hidden)
            boxes = (inverse_sigmoid(refs) + self.entity_bbox_embed(hidden)).sigmoid()
            if entity_padding is not None:
                boxes = refs
            entities, refs = hidden, boxes.detach()
            entity_outputs.append({"pred_logits": logits[:, prefix:], "pred_boxes": boxes[:, prefix:]})
            if dn is not None:
                dn_outputs.append((logits[:, :prefix], boxes[:, :prefix]))

        s, o = self.triplet_embed.weight.chunk(2, dim=-1)
        roles = torch.cat((s + self.role_embed[0], o + self.role_embed[1]), dim=0)
        roles = roles[None].expand(len(entities), -1, -1)
        active = self.prior_slots[:, None]
        s_label, r_label, o_label = self.triplet_priors.unbind(-1)
        sem_s = self.class_embedding(s_label) * active
        sem_o = self.class_embedding(o_label) * active
        semantic = torch.cat((sem_s, sem_o), dim=0)
        predicate = self.predicate_embedding(r_label) * active
        pair = self.triplet_anchors.sigmoid()
        delta = pair.new_tensor((0.02, 0, 0, 0))
        roles_ref = torch.cat(((pair - delta).clamp(0, 1), (pair + delta).clamp(0, 1)), dim=0)
        roles_ref = roles_ref[None].expand(len(entities), -1, -1)
        entity_context = entities[:, prefix:] + self.entity_position(refs[:, prefix:])
        triplet_outputs = []
        for layer in self.triplet_layers:
            roles = layer(roles, semantic, predicate, entity_context, entity_padding, roles_ref, spatial)
            subject, obj = roles.chunk(2, dim=1)
            sub_ref, obj_ref = inverse_sigmoid(roles_ref).chunk(2, dim=1)
            sub_box = (sub_ref + self.sub_bbox_embed(subject)).sigmoid()
            obj_box = (obj_ref + self.obj_bbox_embed(obj)).sigmoid()
            roles_ref = torch.cat((sub_box, obj_box), dim=1).detach()
            triplet_outputs.append({
                "sub_logits": self.sub_class_embed(subject), "sub_boxes": sub_box,
                "obj_logits": self.obj_class_embed(obj), "obj_boxes": obj_box,
                "rel_logits": self.rel_class_embed(torch.cat((subject + predicate, obj + predicate), dim=-1))})

        out = {**entity_outputs[-1], **triplet_outputs[-1]}
        if self.training:
            out.update(losses)
            out["proposals"] = proposals
            if dn_outputs:
                out["denoising"] = (dn_outputs, labels, clean_boxes, positive, valid)
            if self.args.aux_loss:
                out["entity_aux"] = entity_outputs[:-1]
                out["triplet_aux"] = triplet_outputs[:-1]
        elif entity_padding is not None:
            out["sgcls"] = True
        return out


class DTRTCriterion(SetCriterion):
    def proposal_losses(self, prediction, targets):
        # Supervise every nearby anchor. Thin symbols need a local positive even
        # when their initial 8 px box doesn't have high overlap with the grid.
        logits, boxes = prediction["pred_logits"], prediction["pred_boxes"]
        anchors, padding = prediction["anchors"], prediction["padding"]
        classification, matched, truth = [], [], []
        for batch, target in enumerate(targets):
            valid = ~padding[batch]
            local, pred, scores = anchors[batch, valid], boxes[batch, valid], logits[batch, valid]
            gt = target["boxes"]
            labels = torch.full((len(local),), self.num_classes, device=logits.device, dtype=torch.long)
            if len(gt):
                with torch.no_grad():
                    chosen, dist = [], []
                    for chunk in local.split(4096):
                        # Prefer anchors close in both center and log width/height.
                        scale = (chunk[:, None, 2:] + gt[None, :, 2:]) * 0.5
                        distance = ((chunk[:, None, :2] - gt[None, :, :2]).abs() / scale).sum(-1)
                        distance += 0.5 * (chunk[:, None, 2:].log() - gt[None, :, 2:].log()).abs().sum(-1)
                        best, index = distance.min(dim=1)
                        chosen.append(index)
                        dist.append(best)
                    index, distance = torch.cat(chosen), torch.cat(dist)
                    positive = distance < 0.9
                    labels[positive] = target["labels"][index[positive]]
                matched.append(pred[positive])
                truth.append(gt[index[positive]])
            ce = F.cross_entropy(scores, labels, reduction="none")
            pos = labels != self.num_classes
            factor = torch.where(pos, 1.0, 0.1) * (1 - (-ce).exp()).square()
            classification.append((factor * ce).sum() / pos.sum().clamp(min=1))
        ce = torch.stack(classification).mean()
        if not matched:
            return ce + boxes.sum() * 0
        return self.box_class_loss(ce, torch.cat(matched), torch.cat(truth)) + boxes.sum() * 0

    def entity_losses(self, prediction, targets):
        """Supervise encoder proposals and intermediate entity queries."""
        logits, boxes = prediction["pred_logits"], prediction["pred_boxes"]
        padding = prediction.get("padding")
        classes = torch.full_like(logits[..., 0], self.num_classes, dtype=torch.long)
        matched_boxes, target_boxes = [], []
        from scipy.optimize import linear_sum_assignment
        for batch, target in enumerate(targets):
            allowed = (~padding[batch]).nonzero(as_tuple=True)[0] if padding is not None else +                torch.arange(boxes.shape[1], device=boxes.device)
            with torch.no_grad():
                box, gt = boxes[batch, allowed], target["boxes"]
                probability = logits[batch, allowed].softmax(-1)
                cost = -self.matcher.cost_class * probability[:, target["labels"]]
                cost += self.matcher.cost_bbox * torch.cdist(box, gt, p=1)
                cost -= self.matcher.cost_giou * box_ops.generalized_box_iou(
                    box_ops.box_cxcywh_to_xyxy(box), box_ops.box_cxcywh_to_xyxy(gt))
                row, col = linear_sum_assignment(cost.cpu())
                row = allowed[torch.as_tensor(row, device=allowed.device)]
                col = torch.as_tensor(col, device=allowed.device)
                classes[batch, row] = target["labels"][col]
            matched_boxes.append(boxes[batch, row])
            target_boxes.append(gt[col])
        if padding is None:
            ce = F.cross_entropy(logits.transpose(1, 2), classes, self.empty_weight)
        else:
            ce = F.cross_entropy(logits[~padding], classes[~padding], self.empty_weight)
        return self.box_class_loss(ce, torch.cat(matched_boxes), torch.cat(target_boxes))

    def box_class_loss(self, ce, boxes, targets):
        count = max(1, len(targets))
        l1 = F.l1_loss(boxes, targets, reduction="sum") / count
        a, b = box_ops.box_cxcywh_to_xyxy(boxes), box_ops.box_cxcywh_to_xyxy(targets)
        intersection = (torch.minimum(a[:, 2:], b[:, 2:]) - torch.maximum(a[:, :2], b[:, :2])).clamp(min=0).prod(1)
        union = (a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - intersection
        covering = (torch.maximum(a[:, 2:], b[:, 2:]) - torch.minimum(a[:, :2], b[:, :2])).prod(1)
        giou = (1 - intersection / union.clamp(min=1e-12)
                + (covering - union) / covering.clamp(min=1e-12)).sum() / count
        return ce + self.weight_dict["loss_bbox"] * l1 + self.weight_dict["loss_giou"] * giou

    def forward(self, outputs, targets):
        losses = super().forward(outputs, targets)
        if "proposals" not in outputs:
            return losses
        losses["loss_mqs"] = self.proposal_losses(outputs["proposals"], targets)
        for name in ("loss_token_budget", "loss_token_recon"):
            if name in outputs:
                losses[name] = outputs[name]
        if "denoising" in outputs:
            predictions, classes, targets_box, positive, valid = outputs["denoising"]
            vals = []
            for logits, boxes in predictions:
                ce = F.cross_entropy(logits.transpose(1, 2), classes, reduction="none")
                ce = (ce * valid).sum() / valid.sum().clamp(min=1)
                vals.append(self.box_class_loss(ce, boxes[positive], targets_box[positive]))
            losses["loss_cdn"] = torch.stack(vals).mean()
        if outputs.get("entity_aux"):
            losses["loss_entity_aux"] = torch.stack(
                [self.entity_losses(item, targets) for item in outputs["entity_aux"]]).mean()
        if outputs.get("triplet_aux"):
            vals = []
            final_entity = {key: outputs[key].detach() for key in ("pred_logits", "pred_boxes")}
            normalizer = max(1, sum(len(t["boxes"]) + len(t["rel_annotations"]) for t in targets))
            for item in outputs["triplet_aux"]:
                combined = {**final_entity, **item}
                indices = self.matcher(combined, targets)
                ce = self.loss_labels(combined, targets, indices, normalizer, log=False)["loss_ce"]
                coords = self.loss_boxes(combined, targets, indices, normalizer)
                relations = self.loss_relations(combined, targets, indices, normalizer, log=False)["loss_rel"]
                vals.append(ce + sum(coords[k] * self.weight_dict[k] for k in coords)
                            + relations * self.weight_dict["loss_rel"])
            losses["loss_triplet_aux"] = torch.stack(vals).mean()
        return losses


def build_dtrt(args):
    if args.num_classes is None or args.num_classes < 2 or args.num_rel_classes is None or args.num_rel_classes < 2:
        raise ValueError("DTRT needs --num_classes and --num_rel_classes including dataset ID 0")
    if args.hidden_dim % 4 or args.hidden_dim % args.nheads:
        raise ValueError("DTRT hidden width must be divisible by 4 and by nheads")
    if min(args.num_entities, args.num_triplets, args.enc_layers, args.dec_layers,
           args.dtrt_triplet_layers, args.dtrt_sampling_points) < 1:
        raise ValueError("DTRT query counts, model depths and sampling points must be positive")
    if min(args.dtrt_dn_groups, args.dtrt_recon_layers) < 0:
        raise ValueError("DTRT denoising groups and reconstruction depth cannot be negative")
    ratios = tuple(float(r) for r in args.dtrt_keep_ratios.split(","))
    if len(ratios) != 3 or not (0 < ratios[2] <= ratios[1] <= ratios[0] <= 1):
        raise ValueError("DTRT requires three nonincreasing token retention ratios in (0, 1]")
    # Store serializable CLI arguments on checkpoints and pass parsed ratios only to the backbone.
    from copy import copy
    model_args = copy(args)
    model_args.dtrt_keep_ratios = ratios
    model = DTRT(model_args, args.num_classes, args.num_rel_classes)
    weights = {"loss_ce": 1, "loss_bbox": args.bbox_loss_coef, "loss_giou": args.giou_loss_coef,
               "loss_rel": args.rel_loss_coef, "loss_token_recon": args.token_recon_loss_coef,
               "loss_token_budget": args.dtrt_budget_coef, "loss_cdn": args.dtrt_cdn_coef,
               "loss_mqs": 1, "loss_entity_aux": 1, "loss_triplet_aux": 1}
    criterion = DTRTCriterion(args.num_classes, args.num_rel_classes, build_matcher(args),
                             weights, args.eos_coef, ["labels", "boxes", "cardinality", "relations"])
    return model, criterion.to(args.device), {"bbox": PostProcess()}
