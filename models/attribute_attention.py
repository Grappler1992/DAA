"""
Attribute-Aware Attention Module for DAA (Decompose, Align, and Adapt)

This module implements the core attention mechanism that:
1. Decomposes visual features using low-rank adaptation (inspired by HOLa)
2. Aligns features with attribute-specific text embeddings
3. Adapts features through learnable gating (inspired by CMD-SE)

Author: DAA Implementation
Date: 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class AttributeAwareAttention(nn.Module):
    """
    Attribute-Aware Attention with 3 parallel pathways (768-dim).

    Each pathway (pose, contact, spatial) uses an independent AttributeBranch
    to perform low-rank cross-attention between visual features and fixed LLM text embeddings.

    Args:
        input_dim: Visual feature dimension (default: 768 for CLIP ViT-B)
        text_dim: Text feature dimension (default: 768, same as visual)
        rank: Low-rank bottleneck dimension (default: 64)
        num_attributes: Number of attribute types (default: 3)
        num_heads: Number of attention heads (default: 8)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(
        self,
        input_dim: int = 768,  # ✅ Changed from 512 to 768
        text_dim: int = 768,   # ✅ Changed from 512 to 768
        rank: int = 64,
        num_attributes: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()

        self.input_dim = input_dim
        self.text_dim = text_dim
        self.rank = rank
        self.num_attributes = num_attributes

        # 3 parallel branches (pose, contact, spatial)
        self.attr_branches = nn.ModuleList([
            AttributeBranch(input_dim, text_dim, rank, num_heads, dropout)
            for _ in range(num_attributes)
        ])

        # Layer normalization for stability
        self.ln = nn.LayerNorm(input_dim)

    def forward(self, visual_tokens, text_embeds_dict):
        """
        Forward pass of attribute-aware attention.

        Args:
            visual_tokens: [num_pairs, 768] - HO token features
            text_embeds_dict: Dictionary of FIXED attribute text embeddings
                {
                    'pose': [117, 768],     # Fixed LLM embeddings
                    'contact': [117, 768],
                    'spatial': [117, 768]
                }

        Returns:
            attribute_features: List of 3 tensors, each [num_pairs, 768]
                Attribute-enhanced visual features
        """
        attribute_features = []
        attr_names = ['pose', 'contact', 'spatial']

        for i, attr_name in enumerate(attr_names):
            # Apply AttributeBranch (visual queries fixed LLM text)
            attr_feat = self.attr_branches[i](
                visual_tokens,                  # [num_pairs, 768]
                text_embeds_dict[attr_name]     # [117, 768] FIXED
            )

            # Residual connection + normalization
            attr_feat = self.ln(attr_feat + visual_tokens)
            attribute_features.append(attr_feat)

        return attribute_features  # List of 3 x [num_pairs, 768]


class AttributeBranch(nn.Module):
    """
    Single attribute branch with low-rank cross-attention (768-dim).

    Architecture:
        Visual: 768 → down(64) → cross_attn → up(768)
        Text: 768 (fixed) → text_proj(64, fixed weights)

    This module learns to match visual features with fixed LLM text embeddings
    through cross-attention, enabling zero-shot generalization to Unseen verbs.

    Args:
        visual_dim: Visual feature dimension (768 for CLIP ViT-B)
        text_dim: Text feature dimension (768, same as visual)
        rank: Low-rank bottleneck (default: 64)
        num_heads: Number of attention heads (default: 8)
        dropout: Dropout probability (default: 0.1)
    """
    def __init__(self, visual_dim=768, text_dim=768, rank=64,
                 num_heads=8, dropout=0.1):
        super().__init__()

        self.visual_dim = visual_dim
        self.text_dim = text_dim
        self.rank = rank

        # Visual down-projection (LEARNABLE)
        self.visual_down = nn.Linear(visual_dim, rank)

        # Text projection (FIXED, no gradient)
        self.text_proj = nn.Linear(text_dim, rank, bias=False)
        # Initialize with Xavier and then freeze
        nn.init.xavier_uniform_(self.text_proj.weight)
        self.text_proj.requires_grad_(False)

        # Cross-attention (LEARNABLE)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=rank,
            num_heads=max(1, num_heads // 2),  # Fewer heads for low-rank
            dropout=dropout,
            batch_first=True
        )

        # Visual up-projection (LEARNABLE)
        self.visual_up = nn.Linear(rank, visual_dim)

        # Learnable scale parameter (prevents instability)
        self.scale = nn.Parameter(torch.ones(visual_dim) * 1e-9)

        # Layer normalization
        self.ln_visual = nn.LayerNorm(rank)

        # LoRA-style initialization (down=random, up=zero)
        nn.init.kaiming_uniform_(self.visual_down.weight, a=math.sqrt(5))
        if self.visual_down.bias is not None:
            nn.init.zeros_(self.visual_down.bias)
        nn.init.zeros_(self.visual_up.weight)
        if self.visual_up.bias is not None:
            nn.init.zeros_(self.visual_up.bias)

    def forward(self, visual_feat, text_feat):
        """
        Args:
            visual_feat: [num_pairs, 768] - Visual features (HO tokens)
            text_feat: [117, 768] - Fixed LLM attribute embeddings

        Returns:
            [num_pairs, 768] - Attribute-enhanced visual features
        """
        # Visual down-projection
        visual_down = self.visual_down(visual_feat)  # [num_pairs, 64]
        visual_down = F.relu(visual_down)
        visual_down = self.ln_visual(visual_down)

        # Text projection (FIXED weights, no_grad)
        with torch.no_grad():
            text_down = self.text_proj(text_feat)  # [117, 64]
            text_down = F.relu(text_down)

        # Cross-attention (visual queries text)
        cross_output, attn_weights = self.cross_attn(
            query=visual_down.unsqueeze(0),   # [1, num_pairs, 64]
            key=text_down.unsqueeze(0),       # [1, 117, 64]
            value=text_down.unsqueeze(0)
        )
        cross_output = cross_output.squeeze(0)  # [num_pairs, 64]

        # Visual up-projection
        output = self.visual_up(cross_output)  # [num_pairs, 768]
        output = output * self.scale  # Learnable scaling

        return output


class WeightAdaptation(nn.Module):
    """
    Low-rank weight adaptation module (inspired by HOLa).

    Architecture: 768 → down(64) → self_attn → cross_attn → up(768)

    This module:
    1. Down-projects to low-rank space for efficiency
    2. Applies self-attention to refine features
    3. Applies cross-attention with text for alignment
    4. Up-projects back to original dimension

    Args:
        dim: Feature dimension (default: 768)
        rank: Low-rank dimension (default: 64)
        num_heads: Number of attention heads (default: 8)
        dropout: Dropout probability (default: 0.1)
        init_option: Initialization strategy ('lora' or 'xavier')
    """

    def __init__(
        self,
        dim: int = 768,
        rank: int = 64,
        num_heads: int = 8,
        dropout: float = 0.1,
        init_option: str = "lora"
    ):
        super().__init__()

        self.dim = dim
        self.rank = rank

        # Down projection: 768 → 64
        self.down_proj = nn.Linear(dim, rank)

        # Self-attention on low-rank features
        self.self_attn = nn.MultiheadAttention(
            embed_dim=rank,
            num_heads=max(1, num_heads // 2),  # Use fewer heads for low-rank
            dropout=dropout,
            batch_first=True
        )

        # Cross-attention: Query from visual, Key/Value from text
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=rank,
            num_heads=max(1, num_heads // 2),
            dropout=dropout,
            batch_first=True
        )

        # Up projection: 64 → 768
        self.up_proj = nn.Linear(rank, dim)

        # Learnable scale parameter (prevents instability during early training)
        self.scale = nn.Parameter(torch.ones(dim) * 1e-9)

        # Layer normalizations
        self.ln1 = nn.LayerNorm(rank)
        self.ln2 = nn.LayerNorm(rank)

        # Initialization
        self._init_weights(init_option)

    def _init_weights(self, init_option):
        """Initialize weights based on strategy."""
        if init_option == "lora":
            # LoRA-style initialization: down is random, up is zero
            nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
            if self.down_proj.bias is not None:
                nn.init.zeros_(self.down_proj.bias)
            nn.init.zeros_(self.up_proj.weight)
            if self.up_proj.bias is not None:
                nn.init.zeros_(self.up_proj.bias)
        elif init_option == "xavier":
            # Xavier initialization for both
            nn.init.xavier_uniform_(self.down_proj.weight)
            nn.init.xavier_uniform_(self.up_proj.weight)

    def forward(self, visual_feat, text_feat):
        """
        Forward pass of weight adaptation.

        Args:
            visual_feat: [num_pairs, 768] - Visual features (HO tokens)
            text_feat: [num_verbs, 768] - Text features (attribute embeddings)

        Returns:
            out: [num_pairs, 768] - Adapted visual features
        """
        # Down-projection
        x = self.down_proj(visual_feat)  # [num_pairs, 64]
        x = F.relu(x)

        # Self-attention
        x_norm = self.ln1(x)
        x_self, _ = self.self_attn(
            x_norm.unsqueeze(0),  # [1, num_pairs, 64]
            x_norm.unsqueeze(0),
            x_norm.unsqueeze(0)
        )
        x_self = x_self.squeeze(0)  # [num_pairs, 64]
        x = x + x_self  # Residual connection

        # Cross-attention with text
        # Down-project text features as well
        text_down = self.down_proj(text_feat)  # [num_verbs, 64]
        text_down = F.relu(text_down)

        x_norm = self.ln2(x)
        x_cross, attn_weights = self.cross_attn(
            query=x_norm.unsqueeze(0),        # [1, num_pairs, 64]
            key=text_down.unsqueeze(0),       # [1, num_verbs, 64]
            value=text_down.unsqueeze(0)
        )
        x_cross = x_cross.squeeze(0)  # [num_pairs, 64]
        x = x + x_cross  # Residual connection

        # Up-projection
        out = self.up_proj(x)  # [num_pairs, 768]

        # Scaled output (learnable scale prevents gradient explosion)
        out = out * self.scale

        return out


class AdaptiveGating(nn.Module):
    """
    Adaptive gating network to weight attribute branches.

    Inspired by CMD-SE's learnable scalars, this module learns
    how to weight the three attribute branches dynamically.

    Two implementations available:
    1. Learnable scalars (default, simpler)
    2. MLP gating (more expressive)

    Args:
        input_dim: Input feature dimension (default: 768)
        num_attributes: Number of attributes to gate (default: 3)
        gating_type: 'learnable' or 'mlp' (default: 'learnable')
    """

    def __init__(
        self,
        input_dim: int = 768,
        num_attributes: int = 3,
        gating_type: str = 'learnable'
    ):
        super().__init__()

        self.input_dim = input_dim
        self.num_attributes = num_attributes
        self.gating_type = gating_type

        if gating_type == 'learnable':
            # Simple learnable scalars (CMD-SE style)
            # Initialize to equal weights (1/3 each after softmax)
            self.alpha_pose = nn.Parameter(torch.ones(1) * 0.33)
            self.alpha_contact = nn.Parameter(torch.ones(1) * 0.33)
            self.alpha_spatial = nn.Parameter(torch.ones(1) * 0.34)

        elif gating_type == 'mlp':
            # MLP-based gating network
            self.gate_mlp = nn.Sequential(
                nn.Linear(input_dim, input_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(input_dim // 2, num_attributes),
                nn.Softmax(dim=-1)
            )
        else:
            raise ValueError(f"Unknown gating_type: {gating_type}")

    def forward(self, context_feat):
        """
        Compute gating weights for attribute branches.

        Args:
            context_feat: [batch_size, 768] - Context features
                         Typically: global_feat[:, 0] (CLS token)
                         or mean(ho_tokens)

        Returns:
            weights: [batch_size, 3] - Normalized weights for [pose, contact, spatial]
        """
        if self.gating_type == 'learnable':
            # Stack learnable scalars and normalize
            batch_size = context_feat.size(0)
            weights = torch.stack([
                self.alpha_pose.expand(batch_size),
                self.alpha_contact.expand(batch_size),
                self.alpha_spatial.expand(batch_size)
            ], dim=1)  # [batch_size, 3]

            # Softmax normalization
            weights = F.softmax(weights, dim=1)

        elif self.gating_type == 'mlp':
            # MLP gating (already includes softmax)
            weights = self.gate_mlp(context_feat)

        return weights


# Helper function for debugging
def test_attribute_attention():
    """Test AttributeAwareAttention module with dummy data."""
    print("Testing AttributeAwareAttention module...")

    # Create dummy inputs
    num_pairs = 10
    num_verbs = 117
    dim = 768

    visual_tokens = torch.randn(num_pairs, dim)
    text_embeds = {
        'pose': torch.randn(num_verbs, dim),
        'contact': torch.randn(num_verbs, dim),
        'spatial': torch.randn(num_verbs, dim)
    }

    # Create module
    attr_attn = AttributeAwareAttention(input_dim=dim, rank=64)

    # Forward pass
    attr_features = attr_attn(visual_tokens, text_embeds)

    print(f"Input shape: {visual_tokens.shape}")
    print(f"Output: List of {len(attr_features)} tensors")
    for i, feat in enumerate(attr_features):
        print(f"  Attribute {i+1} shape: {feat.shape}")

    assert len(attr_features) == 3
    assert all(feat.shape == (num_pairs, dim) for feat in attr_features)
    print("✓ AttributeAwareAttention test passed!")

    # Test gating
    print("\nTesting AdaptiveGating module...")
    context_feat = torch.randn(2, dim)  # batch_size=2

    gating_learnable = AdaptiveGating(dim, 3, 'learnable')
    gating_mlp = AdaptiveGating(dim, 3, 'mlp')

    weights_learnable = gating_learnable(context_feat)
    weights_mlp = gating_mlp(context_feat)

    print(f"Learnable weights: {weights_learnable}")
    print(f"MLP weights: {weights_mlp}")

    assert weights_learnable.shape == (2, 3)
    assert weights_mlp.shape == (2, 3)
    assert torch.allclose(weights_learnable.sum(dim=1), torch.ones(2), atol=1e-5)
    assert torch.allclose(weights_mlp.sum(dim=1), torch.ones(2), atol=1e-5)
    print("✓ AdaptiveGating test passed!")


if __name__ == "__main__":
    test_attribute_attention()
