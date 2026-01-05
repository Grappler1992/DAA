"""
Unary-pairwise transformer for human-object interaction detection

Fred Zhang <frederic.zhang@anu.edu.au>

The Australian National University
Australian Centre for Robotic Vision
"""
import os
import sys
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch import Tensor
from typing import Optional, List, Dict
from torchvision.ops.boxes import batched_nms, box_iou

import numpy as np
import wandb

from utils.hico_list import hico_verbs_sentence
from utils.vcoco_list import vcoco_verbs_sentence
from utils.hico_utils import reserve_indices
from utils.postprocessor import PostProcess
from utils.ops import binary_focal_loss_with_logits
from utils import hico_text_label

# UV (Unseen Verb) 설정의 20개 Unseen verb indices (0-indexed)
# 학습 데이터에 전혀 등장하지 않는 verb들
UNSEEN_VERB_IDX_UV = [2, 19, 26, 34, 38, 42, 56, 62, 76, 79, 80, 84, 91, 92, 97, 99, 100, 106, 114, 41]
# verb names: inspect, tag, swing, squeeze, herd, install, stop_at, sign, feed, toast,
#             hose, move, stab, sail, dribble, ride, scratch, block, wear, park

from CLIP.clip import build_model
from CLIP.customCLIP import CustomCLIP, tokenize

sys.path.insert(0, 'detr')
from detr.models.backbone import build_backbone
from detr.models.transformer import build_transformer
from detr.models.detr import DETR
from detr.util import box_ops
from detr.util.misc import nested_tensor_from_tensor_list
sys.path.pop(0)


def load_verb_attributes(json_path: str) -> Dict[int, Dict[str, str]]:
    """
    Load pre-generated verb attributes from JSON.

    Args:
        json_path: Path to hico_verb_attributes.json

    Returns:
        Dict mapping verb index to attributes:
        {0: {'verb': 'ride', 'pose': '...', 'contact': '...', 'spatial': '...'},
         1: {...}, ...}
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Convert list to dict indexed by position
    verb_to_attrs = {}
    for i, attr_dict in enumerate(data['verb_attributes']):
        verb_to_attrs[i] = attr_dict

    return verb_to_attrs

class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x

class LAIN(nn.Module):
    def __init__(self,
        args,
        detector: nn.Module,
        postprocessor: nn.Module,
        model: nn.Module,
        object_embedding: torch.tensor,
        human_idx: int, num_classes: int,
        alpha: float = 0.5, gamma: float = 2.0,
        box_score_thresh: float = 0.2, fg_iou_thresh: float = 0.5,
        min_instances: int = 3, max_instances: int = 15,
        object_class_to_target_class: List[list] = None,
        object_n_verb_to_interaction: List[list] = None,
        verb_attributes: Dict = None,  # NEW: DAA

    ) -> None:
        super().__init__()
        self.detector = detector
        self.postprocessor = postprocessor
        self.clip_head = model

        self.register_buffer("object_embedding",object_embedding)

        self.visual_output_dim = model.image_encoder.output_dim
        
        # [수정] numpy 변환을 없애고 그대로 리스트로 저장합니다.
        self.object_n_verb_to_interaction = object_n_verb_to_interaction

        self.args = args

        self.human_idx = human_idx
        self.num_classes = num_classes

        self.alpha = alpha
        self.gamma = gamma

        self.box_score_thresh = box_score_thresh
        self.fg_iou_thresh = fg_iou_thresh

        self.min_instances = min_instances
        self.max_instances = max_instances
        self.object_class_to_target_class = object_class_to_target_class

        self.num_classes = num_classes

        self.dataset = args.dataset
        self.hyper_lambda = args.hyper_lambda

        self.use_insadapter = args.use_insadapter
        self.tp = None
        self.reserve_indices = reserve_indices


        self.priors_initial_dim = self.visual_output_dim + 5
        self.logit_scale_text = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.priors_downproj = MLP(self.priors_initial_dim, 128, args.adapt_dim, 3) # old 512+5


        # ===== REMOVED query_proj for 768-dim redesign =====
        # self.query_proj = MLP(512, 128, 768, 2)  # Old 512 → 768 projection
        # Now we directly use CLIP's 768-dim HO tokens without projection

        # ===== NEW: Attribute-aware modules (DAA) - 768-dim REDESIGNED =====
        if hasattr(args, 'use_attributes') and args.use_attributes:
            from models.attribute_attention import AttributeAwareAttention, AdaptiveGating

            print(f"[DAA] Initializing attribute-aware modules (768-dim)...")

            # Use CLIP ViT-B/16's native 768 dimension
            visual_dim = 768  # args.clip_visual_output_dim_vit

            self.attribute_attention = AttributeAwareAttention(
                input_dim=visual_dim,   # 768 (visual features after projection)
                text_dim=visual_dim,    # 768 (text features after projection)
                rank=args.attr_rank if hasattr(args, 'attr_rank') else 64,
                num_attributes=3,
                num_heads=8,
                dropout=0.1
            )

            # Gating module (context from 768-dim CLS token)
            self.adaptive_gating = AdaptiveGating(
                input_dim=visual_dim,  # 768
                num_attributes=3,
                gating_type=args.attr_gating if hasattr(args, 'attr_gating') else 'learnable'
            )

            # ================= DAA Projection Layers =================
            # Visual feature projection: CLIP output (512-dim) → DAA input (768-dim)
            # Uses identity initialization to preserve original features
            self.daa_input_proj = nn.Linear(512, 768)
            with torch.no_grad():
                # Identity for first 512 dim, zeros for padding (learnable)
                self.daa_input_proj.weight[:512, :] = torch.eye(512)
                self.daa_input_proj.weight[512:, :] = 0.0
                self.daa_input_proj.bias.zero_()

            # [추가] Text feature projection: 512 -> 768 (부활!)
            # 텍스트(512)를 768 공간으로 올려서 비교해야 합니다.
            self.daa_text_proj = nn.Linear(512, 768)
            with torch.no_grad():
                # Identity for first 512 dim, zeros for padding (learnable)
                self.daa_text_proj.weight[:512, :] = torch.eye(512)
                self.daa_text_proj.weight[512:, :] = 0.0
                self.daa_text_proj.bias.zero_()

            # HO token projection: Concatenated HO features (512-dim) → CLIP ViT input (768-dim)
            # Input: Human [256] + Object [256] = [512] (DETR region features)
            # Output: [768] for CLIP ViT-B/16 encoder
            self.ho_proj_768 = nn.Linear(512, 768)
            nn.init.xavier_uniform_(self.ho_proj_768.weight)
            if self.ho_proj_768.bias is not None:
                nn.init.zeros_(self.ho_proj_768.bias)
            # ========================================================

            self.attr_tp = None  # Cache for attribute text features
            self.attr_logits_cache = []  # Store attribute logits for loss

            print(f"[DAA] Attribute modules initialized (dim=768, rank={args.attr_rank if hasattr(args, 'attr_rank') else 64}, "
                  f"gating={args.attr_gating if hasattr(args, 'attr_gating') else 'learnable'})")
        else:
            self.attribute_attention = None
            self.adaptive_gating = None

    def _reset_parameters(self):  ## xxx
        for p in self.context_aware.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for p in self.layer_norm.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def compute_prior_scores(self,
        x: Tensor, y: Tensor, scores: Tensor, object_class: Tensor
    ) -> Tensor:  ### √

        prior_h = torch.zeros(len(x), self.num_classes, device=scores.device)
        prior_o = torch.zeros_like(prior_h)

        # Raise the power of object detection scores during inference
        p = 1.0 if self.training else self.hyper_lambda
        s_h = scores[x].pow(p)
        s_o = scores[y].pow(p)

        # Map object class index to target class index
        # Object class index to target class index is a one-to-many mapping
        target_cls_idx = [self.object_class_to_target_class[obj.item()]
            for obj in object_class[y]]
        # Duplicate box pair indices for each target class
        pair_idx = [i for i, tar in enumerate(target_cls_idx) for _ in tar]
        # Flatten mapped target indices
        flat_target_idx = [t for tar in target_cls_idx for t in tar]

        prior_h[pair_idx, flat_target_idx] = s_h[pair_idx]
        prior_o[pair_idx, flat_target_idx] = s_o[pair_idx]

        return torch.stack([prior_h, prior_o])

    def compute_sim_scores(self, region_props: List[dict], image, priors=None):
        device = image.tensors.device
        boxes_h_collated = []; boxes_o_collated = []
        prior_collated = []; object_class_collated = []
        all_logits = []

        # [1] Get Text Embeddings
        text_features = None
        if self.args.use_prompt:
            if not self.training:
                if self.tp is None: 
                    prompts = self.clip_head.prompt_learner()
                    text_features = self.clip_head.text_encoder(prompts, self.clip_head.tokenized_prompts)
                    # [Standard] 일반적인 정규화로 복귀
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                    self.tp = text_features
                else:
                    text_features = self.tp
            else:
                prompts = self.clip_head.prompt_learner()
                text_features = self.clip_head.text_encoder(prompts, self.clip_head.tokenized_prompts)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # [2] Get Attribute Text Embeddings
        attr_text_features = None
        if hasattr(self.args, 'use_attributes') and self.args.use_attributes:
            if not self.training:
                if self.attr_tp is None:
                    attr_text_features = self.clip_head.encode_attributes()
                    self.attr_tp = attr_text_features
                else:
                    attr_text_features = self.attr_tp
            else:
                attr_text_features = self.clip_head.encode_attributes()

        # [3] Main Loop
        for b_idx, props in enumerate(region_props):
            boxes = props['boxes']
            scores = props['scores']
            labels = props['labels']
            feats = props['feat']

            is_human = labels == self.human_idx
            n_h = torch.sum(is_human); n = len(boxes)
            
            if not torch.all(labels[:n_h]==self.human_idx):
                h_idx = torch.nonzero(is_human).squeeze(1)
                o_idx = torch.nonzero(is_human == 0).squeeze(1)
                perm = torch.cat([h_idx, o_idx])
                boxes = boxes[perm]; scores = scores[perm]
                labels = labels[perm]
                
            if n_h == 0 or n <= 1:
                boxes_h_collated.append(torch.zeros(0, device=device, dtype=torch.int64))
                boxes_o_collated.append(torch.zeros(0, device=device, dtype=torch.int64))
                object_class_collated.append(torch.zeros(0, device=device, dtype=torch.int64))
                prior_collated.append(torch.zeros(2, 0, self.num_classes, device=device))
                continue

            x, y = torch.meshgrid(torch.arange(n, device=device), torch.arange(n, device=device))
            x_keep, y_keep = torch.nonzero(torch.logical_and(x != y, x < n_h)).unbind(1)
            
            if len(x_keep) == 0:
                raise ValueError("There are no valid human-object pairs")

            if self.args.use_hotoken:
                num_tokens = len(x_keep) + 1
                mask = torch.zeros((num_tokens + 196, num_tokens + 196), dtype=torch.bool, device=device)
                mask[:num_tokens, :num_tokens] = ~torch.eye(num_tokens, dtype=torch.bool, device=device)
                mask[-197:, :-197] = True

                ho_concat = torch.cat([feats[x_keep], feats[y_keep]], dim=-1)  # [N, 512]
                ho_tokens = self.ho_proj_768(ho_concat)  # [N, 768]

                la_masks = (boxes,x_keep,y_keep)
                global_feat, local_feat = self.clip_head.image_encoder(image.decompose()[0][b_idx:b_idx + 1],
                                                                       priors[b_idx] if self.args.use_prior else None,
                                                                       ho_tokens,
                                                                       mask,la_masks)

            global_feat = global_feat / global_feat.norm(dim=-1, keepdim=True)

            # ================= DAA Attribute-Aware Attention =================
            logits_attr_contribution = 0.0

            if hasattr(self.args, 'use_attributes') and self.args.use_attributes and attr_text_features is not None:
                # Step 1: Project visual features from CLIP output (512-dim) to DAA input (768-dim)
                # Extract HO pair tokens (exclude CLS token at position -1)
                ho_tokens_feat = global_feat[:, :-1].squeeze(0).float()  # [N, 512]
                if hasattr(self, 'daa_input_proj'):
                    ho_tokens_feat = self.daa_input_proj(ho_tokens_feat)  # [N, 768]
                    # [수정] Projection 후 정규화 추가 - 스케일 일관성 유지
                    ho_tokens_feat = ho_tokens_feat / ho_tokens_feat.norm(dim=-1, keepdim=True)

                # Step 2: Project text features from CLIP output (512-dim) to DAA input (768-dim)
                # CLIP text encoder outputs 512-dim, needs projection to match visual 768-dim
                attr_text_features_proj = {}
                for k, v in attr_text_features.items():
                    # v: [117, 512] -> [117, 768]
                    proj_feat = self.daa_text_proj(v.float())
                    # [수정] Projection 후 정규화 추가 - 스케일 일관성 유지
                    attr_text_features_proj[k] = proj_feat / proj_feat.norm(dim=-1, keepdim=True)
                # {'pose': [117, 768], 'contact': [117, 768], 'spatial': [117, 768]}

                # Step 3: Attribute-aware cross-attention
                # Returns 3 attended features (one per attribute)
                attr_features = self.attribute_attention(ho_tokens_feat, attr_text_features_proj)
                # List of 3 × [N, 768]

                # Step 4: Adaptive gating to combine attributes
                # Use CLS token as context for gating decision
                context_feat = global_feat[:, -1:].float()  # [1, 512]
                if hasattr(self, 'daa_input_proj'):
                    context_feat = self.daa_input_proj(context_feat)  # [1, 768]
                    # [수정] Projection 후 정규화 추가 - 스케일 일관성 유지
                    context_feat = context_feat / context_feat.norm(dim=-1, keepdim=True)
                gate_weights = self.adaptive_gating(context_feat)  # [1, 3], sum=1

                # Step 5: Compute logits for each attribute
                attr_logits = []
                for i, attr_feat in enumerate(attr_features):
                    attr_name = ['pose', 'contact', 'spatial'][i]

                    # Normalize features for cosine similarity
                    attr_feat_norm = attr_feat / attr_feat.norm(dim=-1, keepdim=True)  # [N, 768]
                    # [수정] attr_text_features_proj는 이미 정규화되어 있으므로 재정규화 불필요
                    text_feat_norm = attr_text_features_proj[attr_name]  # [117, 768] (already normalized)

                    # Compute similarity and scale
                    logits_attr = attr_feat_norm @ text_feat_norm.T  # [N, 117]
                    logits_attr = logits_attr * self.logit_scale_text.exp()

                    # Safety: Handle NaN (should not occur with proper initialization)
                    if torch.isnan(logits_attr).any():
                        logits_attr = torch.nan_to_num(logits_attr, nan=0.0)

                    attr_logits.append(logits_attr)  # List of 3 × [N, 117]

                # Step 6: Weighted combination using learned gates
                logits_attr_combined = (
                    gate_weights[0, 0] * attr_logits[0] +  # Pose contribution
                    gate_weights[0, 1] * attr_logits[1] +  # Contact contribution
                    gate_weights[0, 2] * attr_logits[2]    # Spatial contribution
                )  # [N, 117]

                # Safety check for numerical stability
                if torch.isnan(logits_attr_combined).any():
                    logits_attr_combined = torch.nan_to_num(logits_attr_combined, nan=0.0)

                logits_attr_contribution = logits_attr_combined.to(global_feat.dtype)

                # Cache for auxiliary loss computation during training
                if self.training:
                    self.attr_logits_cache.append({
                        'attr_logits': attr_logits,        # Individual attribute logits
                        'gate_weights': gate_weights,      # Learned gating weights
                        'bh_idx': x_keep,                  # Human box indices
                        'bo_idx': y_keep,                  # Object box indices
                        'obj_labels': labels[y_keep]       # Object class labels
                    })

                # For HICO-DET full dataset: Map verb logits [117] to HOI logits [600]
                # Each object class has specific valid HOI interactions
                if self.num_classes != 117:
                    num_pairs = logits_attr_contribution.shape[0]
                    obj_classes = labels[y_keep]
                    # Initialize with -10.0 (low score for invalid HOIs, won't affect training)
                    logits_attr_hoi = torch.ones(num_pairs, 600,
                                                device=logits_attr_contribution.device,
                                                dtype=logits_attr_contribution.dtype) * -10.0

                    # Map valid verb logits to corresponding HOI indices
                    for pair_idx in range(num_pairs):
                        obj_cls = obj_classes[pair_idx].item()
                        if obj_cls < len(self.object_n_verb_to_interaction):
                            valid_hoi_indices = self.object_n_verb_to_interaction[obj_cls]
                            if valid_hoi_indices is not None:
                                for verb_idx, hoi_idx in valid_hoi_indices:
                                    logits_attr_hoi[pair_idx, int(hoi_idx)] = \
                                        logits_attr_contribution[pair_idx, int(verb_idx)]
                    logits_attr_contribution = logits_attr_hoi
            # ============================================================

            # Base logits: Standard CLIP visual-text matching
            global_feat = global_feat[:, :-1]  # Remove CLS token
            logits_text = global_feat @ text_features.T  # [N, num_classes]
            base_logits = logits_text.squeeze(0) * self.logit_scale_text.exp()

            # Final combination: Base logits + Attribute logits
            logits = base_logits  # Default: use base logits only
            if hasattr(self.args, 'use_attributes') and self.args.use_attributes and attr_text_features is not None:
                combine_weight = getattr(self.args, 'attr_combine_weight', 0.5)  # Default: 50-50 mix
                base_logits = torch.nan_to_num(base_logits, nan=0.0)  # Safety check
                
                # [방안 1] Cache base_logits and daa_logits for unseen verb regularization
                if self.training and self.num_classes == 117:
                    # Store for KL-divergence computation
                    self.attr_logits_cache[-1]['base_logits'] = base_logits.detach()
                    self.attr_logits_cache[-1]['daa_logits'] = logits_attr_contribution
                
                # Final logits = (1-α) × base_logits + α × attribute_logits
                logits = (1 - combine_weight) * base_logits + combine_weight * logits_attr_contribution

            boxes_h_collated.append(x_keep)
            boxes_o_collated.append(y_keep)
            object_class_collated.append(labels[y_keep])
            prior_collated.append(self.compute_prior_scores(x_keep, y_keep, scores, labels))
            all_logits.append(logits)

        return all_logits, prior_collated, boxes_h_collated, boxes_o_collated, object_class_collated

    def recover_boxes(self, boxes, size):
        boxes = box_ops.box_cxcywh_to_xyxy(boxes)
        h, w = size
        scale_fct = torch.stack([w, h, w, h])
        boxes = boxes * scale_fct
        return boxes

    def associate_with_ground_truth(self, boxes_h, boxes_o, targets): ## for training
        n = boxes_h.shape[0]
        labels = torch.zeros(n, self.num_classes, device=boxes_h.device)

        gt_bx_h = self.recover_boxes(targets['boxes_h'], targets['size'])
        gt_bx_o = self.recover_boxes(targets['boxes_o'], targets['size'])

        x, y = torch.nonzero(torch.min(
            box_iou(boxes_h, gt_bx_h),
            box_iou(boxes_o, gt_bx_o)
        ) >= self.fg_iou_thresh).unbind(1)
        # print("pair gt,",len(x),len(y))
        # IndexError: tensors used as indices must be long, byte or bool tensors

        if self.num_classes == 117 or self.num_classes == 24 or self.num_classes == 407:
            labels[x, targets['labels'][y]] = 1  ## target['labels']: verb/action
        else:
            labels[x, targets['hoi'][y]] = 1
        # print("#(labels==1) = ", torch.sum(labels))
        return labels

    def compute_interaction_loss(self, boxes, bh, bo, logits, prior, targets): ### loss
        ## bx, bo: indices of boxes
        labels = torch.cat([
            self.associate_with_ground_truth(bx[h], bx[o], target)
            for bx, h, o, target in zip(boxes, bh, bo, targets)
        ])


        prior = torch.cat(prior, dim=1).prod(0)
        x, y = torch.nonzero(prior).unbind(1)
        logits = torch.cat(logits)
        logits = logits[x, y]; prior = prior[x, y]; labels = labels[x, y]


        n_p = len(torch.nonzero(labels))
        if dist.is_initialized():
            world_size = dist.get_world_size()
            n_p = torch.as_tensor([n_p], device='cuda')
            dist.barrier()
            dist.all_reduce(n_p)
            n_p = (n_p / world_size).item()

        # Avoid division by zero (consistent with attribute loss)
        n_p = max(n_p, 1.0)

        # Compute prior-adjusted logits with numerical stability
        adjusted_prob = prior / (1 + torch.exp(-logits) - prior)
        # Clamp to prevent log(0) and log(very_small)
        adjusted_prob = torch.clamp(adjusted_prob, min=1e-6, max=1 - 1e-6)
        adjusted_logits = torch.log(adjusted_prob)

        loss = binary_focal_loss_with_logits(
            adjusted_logits, labels, reduction='sum',
            alpha=self.alpha, gamma=self.gamma
        )

        return loss / n_p

    def _get_verb_labels(self, boxes, bh_idx, bo_idx, target):
        """
        Map HOI labels to verb labels using IoU matching.

        Args:
            boxes: [N, 4] - All detected boxes
            bh_idx: Human box indices for HO pairs
            bo_idx: Object box indices for HO pairs
            target: Ground truth annotation dict

        Returns:
            verb_labels: [num_pairs, 117] - Binary matrix for verb classification
        """
        num_pairs = len(bh_idx)
        verb_labels = torch.zeros(num_pairs, 117, device=boxes.device)

        # Recover boxes to absolute coordinates
        gt_bx_h = self.recover_boxes(target['boxes_h'], target['size'])
        gt_bx_o = self.recover_boxes(target['boxes_o'], target['size'])

        # Get predicted boxes for this batch
        boxes_h = boxes[bh_idx]
        boxes_o = boxes[bo_idx]

        # Find matching pairs based on IoU threshold
        iou_h = box_iou(boxes_h, gt_bx_h)  # [num_pairs, num_gt]
        iou_o = box_iou(boxes_o, gt_bx_o)  # [num_pairs, num_gt]
        min_iou = torch.min(iou_h, iou_o)  # [num_pairs, num_gt]

        # Find matches above threshold
        pair_idx, gt_idx = torch.nonzero(min_iou >= self.fg_iou_thresh).unbind(1)

        # Assign verb labels (target['labels'] contains verb indices)
        if len(pair_idx) > 0:
            gt_verb_labels = target['labels'][gt_idx]  # [num_matches]
            verb_labels[pair_idx, gt_verb_labels] = 1

        return verb_labels

    def compute_attribute_loss(self, boxes, bh, bo, targets):
        """
        Compute auxiliary loss for verb-level attribute predictions.

        Args:
            boxes: List of [N, 4] boxes per batch
            bh: List of human box indices per batch
            bo: List of object box indices per batch
            targets: List of ground truth dicts

        Returns:
            Scalar loss averaged over 3 attributes
        """
        if not hasattr(self, 'attr_logits_cache') or len(self.attr_logits_cache) == 0:
            return torch.tensor(0.0, device=boxes[0].device)

        # Collect verb labels for all pairs in the batch
        verb_labels_list = []
        for bx, h_idx, o_idx, target in zip(boxes, bh, bo, targets):
            verb_labels = self._get_verb_labels(bx, h_idx, o_idx, target)
            verb_labels_list.append(verb_labels)

        # Concatenate all pairs
        all_verb_labels = torch.cat(verb_labels_list, dim=0)  # [total_pairs, 117]

        # Collect attribute logits from cache
        all_attr_logits = [[], [], []]  # 3 attributes
        for cache_item in self.attr_logits_cache:
            attr_logits = cache_item['attr_logits']  # List of 3 x [num_pairs, 117]
            for attr_idx in range(3):
                all_attr_logits[attr_idx].append(attr_logits[attr_idx])

        # Concatenate logits for each attribute
        for attr_idx in range(3):
            all_attr_logits[attr_idx] = torch.cat(all_attr_logits[attr_idx], dim=0)

        # Compute focal loss for each attribute
        losses = []
        n_p = len(torch.nonzero(all_verb_labels))

        # Handle distributed training
        if dist.is_initialized():
            world_size = dist.get_world_size()
            n_p_tensor = torch.as_tensor([n_p], device=all_verb_labels.device)
            dist.barrier()
            dist.all_reduce(n_p_tensor)
            n_p = (n_p_tensor / world_size).item()

        # Avoid division by zero
        n_p = max(n_p, 1.0)

        for attr_idx, attr_name in enumerate(['pose', 'contact', 'spatial']):
            logits = all_attr_logits[attr_idx]  # [total_pairs, 117]

            # Binary focal loss
            loss = binary_focal_loss_with_logits(
                logits, all_verb_labels,
                reduction='sum',
                alpha=self.alpha,
                gamma=self.gamma
            )
            losses.append(loss / n_p)

        # Average over 3 attributes
        total_loss = sum(losses) / 3.0

        # NOTE: Cache is NOT cleared here - will be used by compute_unseen_verb_regularization()
        # Cache will be cleared after all losses are computed

        return total_loss

    def compute_unseen_verb_regularization(self):
        """
        [방안 1] Unseen verb에 대해 DAA가 base CLIP의 일반화를 따르도록 KL-divergence regularization.
        
        UV 설정에서 Unseen verb는 학습 데이터에 전혀 등장하지 않으므로, DAA 모듈이 Seen verb에만
        overfitting되어 Unseen verb에 noise를 추가할 수 있음. 이를 방지하기 위해:
        - Unseen verb에 대해서는 DAA logits이 base CLIP logits을 따르도록 KL-divergence 추가
        - 이를 통해 CLIP의 zero-shot 일반화 능력을 보존
        
        Returns:
            KL-divergence loss for unseen verbs (scalar)
        """
        if not hasattr(self, 'attr_logits_cache') or len(self.attr_logits_cache) == 0:
            return torch.tensor(0.0, device='cuda')
        
        # Check if UV setting (num_classes == 117)
        if self.num_classes != 117:
            return torch.tensor(0.0, device='cuda')
        
        # Collect base_logits and daa_logits from cache
        all_base_logits = []
        all_daa_logits = []
        
        for cache_item in self.attr_logits_cache:
            if 'base_logits' in cache_item and 'daa_logits' in cache_item:
                all_base_logits.append(cache_item['base_logits'])
                all_daa_logits.append(cache_item['daa_logits'])
        
        if len(all_base_logits) == 0:
            return torch.tensor(0.0, device='cuda')
        
        # Concatenate all pairs
        base_logits = torch.cat(all_base_logits, dim=0)  # [total_pairs, 117]
        daa_logits = torch.cat(all_daa_logits, dim=0)    # [total_pairs, 117]
        
        # Get unseen verb indices
        unseen_verb_idx = UNSEEN_VERB_IDX_UV  # [20 indices]
        
        # Temperature scaling for softer distribution (knowledge distillation style)
        temperature = 2.0
        
        # Extract unseen verb logits only
        base_unseen = base_logits[:, unseen_verb_idx] / temperature  # [N, 20]
        daa_unseen = daa_logits[:, unseen_verb_idx] / temperature    # [N, 20]
        
        # KL-divergence: DAA should follow base CLIP for unseen verbs
        # KL(DAA || Base) = sum(DAA * log(DAA / Base))
        kl_loss = F.kl_div(
            F.log_softmax(daa_unseen, dim=-1),
            F.softmax(base_unseen, dim=-1),  # base_logits is already detached in cache
            reduction='batchmean'
        )
        
        # Clear cache after all losses are computed
        self.attr_logits_cache = []
        
        return kl_loss

    def prepare_region_proposals(self, results): ## √ detr extracts the human-object pairs
        region_props = []
        for res in results:
            sc, lb, bx, feat = res.values()

            keep = batched_nms(bx, sc, lb, 0.5)
            sc = sc[keep].view(-1)
            lb = lb[keep].view(-1)
            bx = bx[keep].view(-1, 4)
            feat = feat[keep].view(-1,256)

            keep = torch.nonzero(sc >= self.box_score_thresh).squeeze(1)

            is_human = lb == self.human_idx
            hum = torch.nonzero(is_human).squeeze(1)
            obj = torch.nonzero(is_human == 0).squeeze(1)
            n_human = is_human[keep].sum(); n_object = len(keep) - n_human
            # Keep the number of human and object instances in a specified interval
            if n_human < self.min_instances:
                keep_h = sc[hum].argsort(descending=True)[:self.min_instances]
                keep_h = hum[keep_h]
            elif n_human > self.max_instances:
                keep_h = sc[hum].argsort(descending=True)[:self.max_instances]
                keep_h = hum[keep_h]
            else:
                keep_h = torch.nonzero(is_human[keep]).squeeze(1)
                keep_h = keep[keep_h]

            if n_object < self.min_instances:
                keep_o = sc[obj].argsort(descending=True)[:self.min_instances]
                keep_o = obj[keep_o]
            elif n_object > self.max_instances:
                keep_o = sc[obj].argsort(descending=True)[:self.max_instances]
                keep_o = obj[keep_o]
            else:
                keep_o = torch.nonzero(is_human[keep] == 0).squeeze(1)
                keep_o = keep[keep_o]

            keep = torch.cat([keep_h, keep_o])

            region_props.append(dict(
                boxes=bx[keep],
                scores=sc[keep],
                labels=lb[keep],
                feat=feat[keep]
            ))

        return region_props

    def get_prior(self, region_props, image_size): ##  for adapter module training

        max_feat = self.priors_initial_dim
        max_length = max(rep['boxes'].shape[0] for rep in region_props)
        priors = torch.zeros((len(region_props),14,14), dtype=torch.float32, device=region_props[0]['boxes'].device)


        priors_dim = torch.zeros((len(region_props),14,14,max_feat), dtype=torch.float32, device=region_props[0]['boxes'].device)
        img_h, img_w = image_size.unbind(-1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)

        for b_idx, props in enumerate(region_props):
            boxes = props['boxes'] * (14 / scale_fct[b_idx][None,:])
            scores = props['scores']
            labels = props['labels']
            priors[b_idx] = len(boxes)


            boxes[:, 2:] += 0.5
            new_boxes = torch.round(boxes).long()

            for inb, nb in enumerate(new_boxes):
                x1_scaled, y1_scaled, x2_scaled, y2_scaled = nb
                #idx_mask = torch.zeros((14, 14), dtype=torch.bool).to(mask.device)
                priors[b_idx,y1_scaled:y2_scaled, x1_scaled:x2_scaled] = inb

            is_human = labels == self.human_idx
            n_h = torch.sum(is_human); n = len(boxes)
            if n_h == 0 or n <= 1:
                print(n_h,n)
                # sys.exit()

            boxes = torch.cat([boxes,torch.tensor([[-1,-1,-1,-1.]]).to(boxes)],dim=0)
            labels = torch.cat([labels,torch.tensor([80]).to(boxes)],dim=0).long()
            scores = torch.cat([scores,torch.tensor([-1.]).to(boxes)],dim=0)

            object_embs = self.object_embedding[labels]

            sb = torch.cat((scores.unsqueeze(-1),boxes),dim=-1)
            sb_feat = sb[priors[b_idx].long()]
            obj_feat = object_embs[priors[b_idx].long()]

            prior_feat = torch.cat([sb_feat,obj_feat],dim=-1)
            priors_dim[b_idx] = prior_feat

        priors = self.priors_downproj(priors_dim)

        return priors


    def forward(self,
        images: List[Tensor],
        targets: Optional[List[dict]] = None
    ) -> List[dict]:

        if self.training and targets is None:
            raise ValueError("In training mode, targets should be passed")

        batch_size = len(images)
        images_orig = [im[0].float() for im in images]
        images_clip = [im[1] for im in images]
        device = images_clip[0].device
        image_sizes = torch.as_tensor([
            im.size()[-2:] for im in images_clip
        ], device=device)
        image_sizes_orig = torch.as_tensor([
            im.size()[-2:] for im in images_orig
            ], device=device)


        if isinstance(images_orig, (list, torch.Tensor)):
            images_orig = nested_tensor_from_tensor_list(images_orig)
        features, pos = self.detector.backbone(images_orig)
        src, mask = features[-1].decompose()
        # assert mask is not None2
        hs, detr_memory = self.detector.transformer(self.detector.input_proj(src), mask, self.detector.query_embed.weight, pos[-1])
        outputs_class = self.detector.class_embed(hs) # 6x8x100x81 or 6x8x100x92
        outputs_coord = self.detector.bbox_embed(hs).sigmoid() # 6x8x100x4
        if self.dataset == 'vcoco' and outputs_class.shape[-1] == 92:
            outputs_class = outputs_class[:, :, :, self.reserve_indices]
            assert outputs_class.shape[-1] == 81, 'reserved shape NOT match 81'

        results = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1], 'feats': hs[-1]}
        results = self.postprocessor(results, image_sizes)
        region_props = self.prepare_region_proposals(results)

        priors = self.get_prior(region_props,image_sizes)

        # with amp.autocast(enabled=True):
        images_clip = nested_tensor_from_tensor_list(images_clip)

        logits, prior, bh, bo, objects = self.compute_sim_scores(region_props,images_clip,priors)
        boxes = [r['boxes'] for r in region_props]

        if self.training:
            interaction_loss = self.compute_interaction_loss(boxes, bh, bo, logits, prior, targets)

            loss_dict = dict(
                interaction_loss=interaction_loss
            )

            # NEW: Add attribute loss if enabled
            if hasattr(self.args, 'use_attributes') and self.args.use_attributes:
                attr_loss = self.compute_attribute_loss(boxes, bh, bo, targets)
                attr_loss_weight = getattr(self.args, 'attr_loss_weight', 0.5)
                loss_dict['attribute_loss'] = attr_loss
                loss_dict['weighted_attr_loss'] = attr_loss * attr_loss_weight

                # [방안 1] Unseen verb KL-divergence regularization
                # UV 설정에서 Unseen verb에 대해 DAA가 base CLIP을 따르도록 regularization
                unseen_verb_reg = self.compute_unseen_verb_regularization()
                unseen_verb_reg_weight = getattr(self.args, 'unseen_verb_reg_weight', 0.1)
                loss_dict['unseen_verb_reg'] = unseen_verb_reg
                loss_dict['weighted_unseen_verb_reg'] = unseen_verb_reg * unseen_verb_reg_weight

                # Total loss includes weighted attribute loss + unseen verb regularization
                loss_dict['total_loss'] = interaction_loss + attr_loss * attr_loss_weight + unseen_verb_reg * unseen_verb_reg_weight

            if self.args.local_rank == 0:
                wandb.log(loss_dict)

            return loss_dict

        if len(logits) == 0:
            print(targets)
            return None

        detections = self.postprocessing(boxes, bh, bo, logits, prior, objects, image_sizes)
        return detections

    def postprocessing(self, boxes, bh, bo, logits, prior, objects, image_sizes): ### √
        n = [len(b) for b in bh]
        logits = torch.cat(logits)
        logits = logits.split(n)

        detections = []
        for bx, h, o, lg, pr, obj, size,  in zip(
                boxes, bh, bo, logits, prior, objects, image_sizes,
        ):
            pr = pr.prod(0)
            x, y = torch.nonzero(pr).unbind(1)
            scores = torch.sigmoid(lg[x, y])

            detections.append(dict(
                boxes=bx, pairing=torch.stack([h[x], o[x]]),
                scores=scores * pr[x, y], labels=y,
                objects=obj[x], size=size
            ))

        return detections

@torch.no_grad()
def get_obj_text_emb(args, clip_model, obj_class_names):
    obj_text_inputs = torch.cat([tokenize(obj_text) for obj_text in obj_class_names])
    with torch.no_grad():
        obj_text_embedding = clip_model.encode_text(obj_text_inputs)
        object_embedding = obj_text_embedding
        # obj_text_embedding = obj_text_embedding[hoi_obj_list,:]
    return object_embedding


def build_detector(args, class_corr, object_n_verb_to_interaction, clip_model_path):
    # build DETR
    num_classes = 80
    if args.dataset == 'vcoco' and 'e632da11' in args.pretrained:
        num_classes = 91

    backbone = build_backbone(args)
    transformer = build_transformer(args)

    detr = DETR(
        backbone,
        transformer,
        num_classes=num_classes,
        num_queries=args.num_queries,
        aux_loss=args.aux_loss,
    )

    postprocessors = {'bbox': PostProcess()}

    # detr, _, postprocessors = build_model(args)
    if os.path.exists(args.pretrained):
        if dist.get_rank() == 0:
            print(f"Load weights for the object detector from {args.pretrained}")
        if 'e632da11' in args.pretrained:
            detr.load_state_dict(torch.load(args.pretrained, map_location='cpu', weights_only=False)['model'])
        else:
            detr.load_state_dict(torch.load(args.pretrained, map_location='cpu', weights_only=False)['model_state_dict'])

    clip_state_dict = torch.load(clip_model_path, map_location="cpu", weights_only=False).state_dict()
    clip_model = build_model(state_dict=clip_state_dict, use_adapter=args.use_insadapter, adapter_pos=args.adapter_pos, args=args)

    if args.num_classes == 117:
        classnames = hico_verbs_sentence
    elif args.num_classes == 24:
        classnames = vcoco_verbs_sentence
    elif args.num_classes == 600:
        classnames = list(hico_text_label.hico_text_label.values())
    else:
        raise NotImplementedError

    # NEW: Load verb attributes if enabled
    verb_attributes = None
    if hasattr(args, 'use_attributes') and args.use_attributes:
        attr_json_path = getattr(args, 'attr_json_path', 'data/hico_verb_attributes.json')
        if dist.get_rank() == 0:
            print(f"[DAA] Loading verb attributes from {attr_json_path}")
        verb_attributes = load_verb_attributes(attr_json_path)
        if dist.get_rank() == 0:
            print(f"[DAA] Loaded {len(verb_attributes)} verb attributes")

    model = CustomCLIP(args, classnames=classnames, clip_model=clip_model, verb_attributes=verb_attributes)

    obj_class_names = [obj[1] for obj in hico_text_label.hico_obj_text_label]

    object_embedding = get_obj_text_emb(args, clip_model=clip_model, obj_class_names=obj_class_names)
    object_embedding = object_embedding.clone().detach()

    detector = LAIN(args,
        detr, postprocessors['bbox'], model, object_embedding,
        human_idx=args.human_idx, num_classes=args.num_classes,
        alpha=args.alpha, gamma=args.gamma,
        box_score_thresh=args.box_score_thresh,
        fg_iou_thresh=args.fg_iou_thresh,
        min_instances=args.min_instances,
        max_instances=args.max_instances,
        object_class_to_target_class=class_corr,
        object_n_verb_to_interaction=object_n_verb_to_interaction,
        verb_attributes=verb_attributes,
    )

    return detector

