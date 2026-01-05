#!/usr/bin/env python
"""
DAA Installation Verification Script

Run this to verify all DAA components are properly installed.
Usage: python verify_installation.py
"""

import os
import sys
from pathlib import Path

def check_file(path, description):
    """Check if a file exists."""
    if os.path.exists(path):
        print(f"✅ {description}: {path}")
        return True
    else:
        print(f"❌ {description} MISSING: {path}")
        return False

def check_code_modification(filepath, search_string, description):
    """Check if a file contains specific modifications."""
    if not os.path.exists(filepath):
        print(f"❌ {description}: File {filepath} not found")
        return False

    with open(filepath, 'r') as f:
        content = f.read()
        if search_string in content:
            print(f"✅ {description}")
            return True
        else:
            print(f"❌ {description} - Modification not found")
            return False

def main():
    print("=" * 70)
    print("DAA (Decompose, Align, and Adapt) Installation Verification")
    print("=" * 70)

    all_checks_passed = True

    # Check new files
    print("\n### New Files ###")
    new_files = [
        ("data_preparation/generate_attributes.py", "Attribute generation script"),
        ("models/attribute_attention.py", "Core DAA modules"),
        ("scripts/training/UV_DAA.sh", "UV training script"),
        ("scripts/training/UO_DAA.sh", "UO training script"),
        ("scripts/training/RF-UC_DAA.sh", "RF-UC training script"),
        ("scripts/training/NF-UC_DAA.sh", "NF-UC training script"),
        ("DAA_Implementation_Plan.md", "Implementation plan"),
        ("DAA_Implementation_Guide_Phase4-6.md", "Phase 4-6 guide"),
        ("DAA_Implementation_Summary.md", "Summary document"),
        ("QUICK_START.md", "Quick start guide"),
    ]

    for filepath, desc in new_files:
        all_checks_passed &= check_file(filepath, desc)

    # Check modified files
    print("\n### Modified Files ###")
    modifications = [
        ("models/LAIN.py", "load_verb_attributes", "LAIN: load_verb_attributes()"),
        ("models/LAIN.py", "AttributeAwareAttention", "LAIN: AttributeAwareAttention module"),
        ("models/LAIN.py", "compute_attribute_loss", "LAIN: compute_attribute_loss()"),
        ("CLIP/customCLIP.py", "AttributePromptLearner", "CLIP: AttributePromptLearner class"),
        ("CLIP/customCLIP.py", "encode_attributes", "CLIP: encode_attributes()"),
        ("utils/args.py", "--use_attributes", "Args: --use_attributes flag"),
        ("utils/args.py", "--attr_rank", "Args: --attr_rank parameter"),
        ("main.py", "attribute_attention", "Main: attribute module gradients"),
    ]

    for filepath, search_str, desc in modifications:
        all_checks_passed &= check_code_modification(filepath, search_str, desc)

    # Check dependencies (optional)
    print("\n### Python Dependencies ###")
    try:
        import torch
        print(f"✅ PyTorch: {torch.__version__}")
    except ImportError:
        print("❌ PyTorch not found")
        all_checks_passed = False

    try:
        import json
        print("✅ JSON module available")
    except ImportError:
        print("❌ JSON module not found")
        all_checks_passed = False

    # Check data directory
    print("\n### Data Directory ###")
    if not os.path.exists("data"):
        print("⚠️  WARNING: 'data/' directory does not exist")
        print("   You will need to create it before generating attributes")
        print("   Run: mkdir -p data")
    else:
        print("✅ 'data/' directory exists")

    if not os.path.exists("data/hico_verb_attributes.json"):
        print("⚠️  WARNING: 'data/hico_verb_attributes.json' not found")
        print("   This file is REQUIRED for training!")
        print("   Run: cd data_preparation && python generate_attributes.py")
    else:
        print("✅ 'data/hico_verb_attributes.json' exists")
        # Validate JSON
        try:
            import json
            with open("data/hico_verb_attributes.json", 'r') as f:
                data = json.load(f)
                num_verbs = len(data.get('verb_attributes', []))
                print(f"   → Contains {num_verbs} verb attributes")
                if num_verbs == 113:
                    print("   ✅ Correct number of verbs (113 HICO-DET verbs)")
                elif num_verbs == 117:
                    print("   ✅ Correct number of verbs (117)")
                else:
                    print(f"   ⚠️  Expected 113 or 117 verbs, found {num_verbs}")
        except Exception as e:
            print(f"   ❌ Error loading JSON: {e}")

    # Final summary
    print("\n" + "=" * 70)
    if all_checks_passed:
        print("✅ ALL CHECKS PASSED!")
        print("\nNext steps:")
        print("1. Generate attributes: cd data_preparation && python generate_attributes.py")
        print("2. Test modules: cd models && python attribute_attention.py")
        print("3. Run training: bash scripts/training/UV_DAA.sh")
    else:
        print("❌ SOME CHECKS FAILED!")
        print("\nPlease review the errors above and fix missing components.")
    print("=" * 70)

    return 0 if all_checks_passed else 1

if __name__ == "__main__":
    sys.exit(main())
