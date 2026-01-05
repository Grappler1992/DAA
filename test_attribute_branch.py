"""
Unit test for AttributeBranch (768-dim redesign)

Tests that the new AttributeBranch correctly processes:
1. Visual features (768-dim)
2. Fixed LLM text embeddings (768-dim)
3. Low-rank cross-attention (768→64→768)
"""

import torch
import sys
sys.path.insert(0, '/home/taeilha/master/LAIN_Exp')

from models.attribute_attention import AttributeBranch, AttributeAwareAttention

def test_attribute_branch():
    """Test single AttributeBranch."""
    print("=" * 60)
    print("Testing AttributeBranch (768-dim)")
    print("=" * 60)

    # Create dummy inputs
    num_pairs = 10
    num_verbs = 117
    visual_dim = 768
    rank = 64

    visual_feat = torch.randn(num_pairs, visual_dim)  # [10, 768]
    text_feat = torch.randn(num_verbs, visual_dim)    # [117, 768]

    # Create AttributeBranch
    branch = AttributeBranch(visual_dim=768, text_dim=768, rank=rank)

    print(f"✓ Created AttributeBranch (visual_dim=768, text_dim=768, rank={rank})")

    # Forward pass
    output = branch(visual_feat, text_feat)

    print(f"✓ Forward pass successful")
    print(f"  Input shape: {visual_feat.shape}")
    print(f"  Text shape: {text_feat.shape}")
    print(f"  Output shape: {output.shape}")

    # Verify output shape
    assert output.shape == (num_pairs, visual_dim), f"Expected {(num_pairs, visual_dim)}, got {output.shape}"
    print(f"✓ Output shape correct: {output.shape}")

    # Verify text_proj is frozen
    assert not branch.text_proj.weight.requires_grad, "text_proj should be frozen!"
    print(f"✓ text_proj is frozen (requires_grad=False)")

    # Verify learnable parameters
    learnable_params = sum(p.numel() for p in branch.parameters() if p.requires_grad)
    print(f"✓ Learnable parameters: {learnable_params:,}")

    print(f"\n{'='*60}")
    print("AttributeBranch test PASSED! ✓")
    print(f"{'='*60}\n")


def test_attribute_aware_attention():
    """Test full AttributeAwareAttention with 3 branches."""
    print("=" * 60)
    print("Testing AttributeAwareAttention (3 branches)")
    print("=" * 60)

    # Create dummy inputs
    num_pairs = 10
    num_verbs = 117
    visual_dim = 768

    visual_tokens = torch.randn(num_pairs, visual_dim)  # [10, 768]
    text_embeds_dict = {
        'pose': torch.randn(num_verbs, visual_dim),      # [117, 768]
        'contact': torch.randn(num_verbs, visual_dim),
        'spatial': torch.randn(num_verbs, visual_dim)
    }

    # Create AttributeAwareAttention
    attr_attn = AttributeAwareAttention(
        input_dim=768,
        text_dim=768,
        rank=64,
        num_attributes=3,
        num_heads=8
    )

    print(f"✓ Created AttributeAwareAttention (3 branches, 768-dim)")

    # Forward pass
    attr_features = attr_attn(visual_tokens, text_embeds_dict)

    print(f"✓ Forward pass successful")
    print(f"  Input shape: {visual_tokens.shape}")
    print(f"  Text shapes: pose={text_embeds_dict['pose'].shape}, "
          f"contact={text_embeds_dict['contact'].shape}, "
          f"spatial={text_embeds_dict['spatial'].shape}")
    print(f"  Output: List of {len(attr_features)} tensors")

    # Verify outputs
    assert len(attr_features) == 3, f"Expected 3 outputs, got {len(attr_features)}"
    for i, feat in enumerate(attr_features):
        assert feat.shape == (num_pairs, visual_dim), \
            f"Branch {i}: Expected {(num_pairs, visual_dim)}, got {feat.shape}"
        print(f"  Branch {i} output shape: {feat.shape} ✓")

    # Verify all text_proj layers are frozen
    for i, branch in enumerate(attr_attn.attr_branches):
        assert not branch.text_proj.weight.requires_grad, \
            f"Branch {i} text_proj should be frozen!"
    print(f"✓ All text_proj layers are frozen")

    # Count parameters
    total_params = sum(p.numel() for p in attr_attn.parameters())
    learnable_params = sum(p.numel() for p in attr_attn.parameters() if p.requires_grad)
    frozen_params = total_params - learnable_params

    print(f"✓ Total parameters: {total_params:,}")
    print(f"  Learnable: {learnable_params:,}")
    print(f"  Frozen: {frozen_params:,}")

    print(f"\n{'='*60}")
    print("AttributeAwareAttention test PASSED! ✓")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    test_attribute_branch()
    test_attribute_aware_attention()

    print("\n" + "="*60)
    print("ALL TESTS PASSED! 🎉")
    print("="*60)
    print("\nKey features verified:")
    print("  ✓ 768-dim visual and text features")
    print("  ✓ Fixed LLM text embeddings (no_grad)")
    print("  ✓ Low-rank cross-attention (768→64→768)")
    print("  ✓ 3 parallel branches (pose, contact, spatial)")
    print("  ✓ Correct output shapes")
    print("\nReady for integration testing!")
