"""
Generate attribute descriptions for HICO-DET verbs using LLM API
Inspired by CMD-SE's body parts generation approach

This script generates T_pose, T_contact, and T_spatial descriptions
for 117 HICO-DET verbs to enable fine-grained zero-shot HOI detection.

Usage:
    python generate_attributes.py --output_path data/hico_verb_attributes.json
"""

import json
import os
import argparse
from typing import Dict, List
import time

# HICO-DET 117 verbs
HICO_VERBS = [
    "adjust", "assemble", "block", "blow", "board", "break", "brush_with",
    "buy", "carry", "catch", "chase", "check", "clean", "control", "cook",
    "cut", "cut_with", "direct", "drag", "dribble", "drink_with", "drive",
    "dry", "eat", "eat_at", "exit", "feed", "fill", "fly", "greet", "groom",
    "hit", "hold", "hop_on", "hose", "hug", "hunt", "inspect", "install",
    "jump", "kick", "kiss", "lasso", "launch", "lick", "lie_on", "lift",
    "light", "load", "lose", "make", "milk", "move", "no_interaction", "open",
    "operate", "pack", "paint", "park", "pay", "peel", "pet", "pick",
    "pick_up", "point", "pour", "pull", "push", "race", "read", "release",
    "repair", "ride", "row", "run", "sail", "scratch", "serve", "set",
    "shear", "sign", "sip", "sit_at", "sit_on", "slide", "smell", "spin",
    "squeeze", "stab", "stand_on", "stand_under", "stick", "stir", "stop_at",
    "straddle", "swing", "tag", "talk_on", "teach", "text_on", "throw",
    "tie", "toast", "train", "turn", "type_on", "walk", "wash", "watch",
    "wave", "wear", "wield", "zip"
]


def generate_verb_attributes_manual(verb: str) -> Dict[str, str]:
    """
    Generate 3 attribute descriptions for a single verb.

    TODO: Replace this with actual LLM API calls (OpenAI, Anthropic, etc.)

    For now, this is a template function. You should:
    1. Set up your LLM API credentials
    2. Implement the three-step prompting strategy:
       - Step 1: Generate pose description
       - Step 2: Generate contact description
       - Step 3: Generate spatial description

    Returns:
        {
            "verb": verb_name,
            "pose": "description of body posture/configuration",
            "contact": "description of hand/body contact with object",
            "spatial": "description of spatial relationship"
        }
    """

    # Example template - replace with actual LLM generation
    # You can use OpenAI API, Anthropic Claude API, or any other LLM

    pose_prompt = f"""For the action "{verb}" in human-object interaction:
Describe the typical body posture and configuration a person adopts when performing this action.
Focus on: body position, limb arrangement, overall stance.
Keep it concise (1-2 sentences)."""

    contact_prompt = f"""For the action "{verb}" in human-object interaction:
Describe how the person's hands or body typically make contact with the object.
Focus on: touch points, grip type, contact area, force applied.
Keep it concise (1-2 sentences)."""

    spatial_prompt = f"""For the action "{verb}" in human-object interaction:
Describe the typical spatial relationship between the person and object.
Focus on: relative position, distance, orientation, alignment.
Keep it concise (1-2 sentences)."""

    print(f"\n=== Generating attributes for: {verb} ===")
    print(f"Pose prompt: {pose_prompt}")
    print(f"Contact prompt: {contact_prompt}")
    print(f"Spatial prompt: {spatial_prompt}")

    # PLACEHOLDER: Replace this with actual LLM API calls
    # Example using OpenAI (uncomment and add your API key):
    """
    import openai
    openai.api_key = "your-api-key-here"

    pose_response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": pose_prompt}],
        temperature=0.7,
        max_tokens=100
    )
    pose_desc = pose_response.choices[0].message.content.strip()

    # Similar for contact and spatial
    """

    # For now, return template
    return {
        "verb": verb,
        "pose": f"[TODO: LLM-generated pose description for {verb}]",
        "contact": f"[TODO: LLM-generated contact description for {verb}]",
        "spatial": f"[TODO: LLM-generated spatial description for {verb}]"
    }


def postprocess_description(desc: str) -> str:
    """
    Post-process LLM-generated descriptions to remove redundancy.

    Heuristic rules:
    - Remove redundant phrases ("typically", "usually", "generally")
    - Limit to 15 words
    - Clean up punctuation
    """
    # Remove common redundant words
    redundant_words = ["typically", "usually", "generally", "often", "commonly"]
    for word in redundant_words:
        desc = desc.replace(word, "").replace(word.capitalize(), "")

    # Clean up extra spaces
    desc = " ".join(desc.split())

    # Limit word count
    words = desc.split()
    if len(words) > 15:
        desc = " ".join(words[:15]) + "..."

    return desc.strip()


def generate_all_attributes(use_cache: bool = True, cache_path: str = None) -> List[Dict]:
    """
    Generate attributes for all 117 HICO-DET verbs.

    Args:
        use_cache: If True, load from cache if available
        cache_path: Path to cache file

    Returns:
        List of attribute dictionaries
    """
    if use_cache and cache_path and os.path.exists(cache_path):
        print(f"Loading cached attributes from {cache_path}")
        with open(cache_path, 'r') as f:
            data = json.load(f)
        return data['verb_attributes']

    verb_attributes = []

    print(f"Generating attributes for {len(HICO_VERBS)} verbs...")
    print("=" * 60)

    for i, verb in enumerate(HICO_VERBS):
        print(f"\nProgress: {i+1}/{len(HICO_VERBS)}")

        # Generate attributes
        attrs = generate_verb_attributes_manual(verb)

        # Post-process
        attrs['pose'] = postprocess_description(attrs['pose'])
        attrs['contact'] = postprocess_description(attrs['contact'])
        attrs['spatial'] = postprocess_description(attrs['spatial'])

        verb_attributes.append(attrs)

        # Rate limiting (if using API)
        # time.sleep(0.5)

    return verb_attributes


def save_attributes(verb_attributes: List[Dict], output_path: str):
    """Save generated attributes to JSON file."""
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    output_data = {
        "metadata": {
            "num_verbs": len(HICO_VERBS),
            "attributes": ["pose", "contact", "spatial"],
            "generation_method": "LLM two-step prompting (manual template)",
            "description": "Verb-level attribute descriptions for HICO-DET zero-shot HOI detection"
        },
        "verb_attributes": verb_attributes
    }

    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n{'='*60}")
    print(f"✓ Saved {len(verb_attributes)} verb attributes to {output_path}")
    print(f"{'='*60}")


def validate_attributes(json_path: str):
    """Validate the generated JSON file."""
    with open(json_path, 'r') as f:
        data = json.load(f)

    print("\n=== Validation Results ===")
    print(f"Number of verbs: {len(data['verb_attributes'])}")
    print(f"Expected: {len(HICO_VERBS)}")

    # Check all verbs present
    generated_verbs = {attr['verb'] for attr in data['verb_attributes']}
    expected_verbs = set(HICO_VERBS)

    missing = expected_verbs - generated_verbs
    extra = generated_verbs - expected_verbs

    if missing:
        print(f"⚠ Missing verbs: {missing}")
    if extra:
        print(f"⚠ Extra verbs: {extra}")

    # Check attribute completeness
    for attr in data['verb_attributes']:
        if 'pose' not in attr or 'contact' not in attr or 'spatial' not in attr:
            print(f"⚠ Incomplete attributes for: {attr['verb']}")

    if not missing and not extra:
        print("✓ All verbs present and complete!")


def main():
    parser = argparse.ArgumentParser(description="Generate verb attributes for HICO-DET")
    parser.add_argument('--output_path', type=str,
                        default='data/hico_verb_attributes.json',
                        help='Output JSON file path')
    parser.add_argument('--cache_path', type=str, default=None,
                        help='Path to cache file (for incremental generation)')
    parser.add_argument('--validate_only', action='store_true',
                        help='Only validate existing JSON file')

    args = parser.parse_args()

    if args.validate_only:
        if os.path.exists(args.output_path):
            validate_attributes(args.output_path)
        else:
            print(f"Error: {args.output_path} does not exist")
        return

    # Generate attributes
    verb_attributes = generate_all_attributes(
        use_cache=args.cache_path is not None,
        cache_path=args.cache_path
    )

    # Save to JSON
    save_attributes(verb_attributes, args.output_path)

    # Validate
    validate_attributes(args.output_path)

    print("\n" + "="*60)
    print("NEXT STEPS:")
    print("1. Review the generated attributes in:", args.output_path)
    print("2. Manually refine top 20 frequent verbs for quality")
    print("3. Replace generate_verb_attributes_manual() with actual LLM API")
    print("4. Re-run to generate final attributes")
    print("="*60)


if __name__ == "__main__":
    main()
