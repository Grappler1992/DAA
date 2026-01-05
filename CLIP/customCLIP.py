from collections import OrderedDict
from typing import Tuple, Union, List

import torch
import torch.nn as nn
import packaging

from CLIP.simple_tokenizer import SimpleTokenizer as _Tokenizer

class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x

class PromptLearner(nn.Module):
    def __init__(self, args, classnames, clip_model):
        super().__init__()
        self.args = args
        n_cls = len(classnames)
        n_ctx = args.N_CTX # cfg.TRAINER.COOP.N_CTX
        ctx_init = args.CTX_INIT ## cfg.TRAINER.COOP.CTX_INIT
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        # clip_imsize = clip_model.visual.input_resolution
        # cfg_imsize = cfg.INPUT.SIZE[0]
        # assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init:
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            # random initialization
            if args.CSC: # cfg.TRAINER.COOP.CSC:
                print("Initializing class-specific contexts")
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                print("Initializing a generic context")
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized


        # classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
        self.class_token_position = args.CLASS_TOKEN_POSITION  # cfg.TRAINER.COOP.CLASS_TOKEN_POSITION

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix


        if self.class_token_position == "end":
            prompts = torch.cat(
                [
                    prefix,  # (n_cls, 1, dim)
                    ctx,     # (n_cls, n_ctx, dim)
                    suffix,  # (n_cls, *, dim)
                ],
                dim=1,
            )

        elif self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i_half1 = ctx[i : i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i : i + 1, half_n_ctx:, :]
                prompt = torch.cat(
                    [
                        prefix_i,     # (1, 1, dim)
                        ctx_i_half1,  # (1, n_ctx//2, dim)
                        class_i,      # (1, name_len, dim)
                        ctx_i_half2,  # (1, n_ctx//2, dim)
                        suffix_i,     # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        elif self.class_token_position == "front":
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i = ctx[i : i + 1, :, :]
                prompt = torch.cat(
                    [
                        prefix_i,  # (1, 1, dim)
                        class_i,   # (1, name_len, dim)
                        ctx_i,     # (1, n_ctx, dim)
                        suffix_i,  # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        else:
            raise ValueError

        return prompts


class AttributeTextEncoder(nn.Module):
    """
    Encode LLM attribute descriptions as fixed CLIP text embeddings.

    This module encodes attribute descriptions once during initialization
    and keeps them fixed (no_grad) during training. This allows Unseen verbs
    to leverage LLM knowledge through learned cross-attention.

    Args:
        verb_attributes_dict: {0: {'verb': 'ride', 'pose': '...', 'contact': '...', 'spatial': '...'}, ...}
        clip_model: Pretrained CLIP model
    """
    def __init__(self, verb_attributes_dict, clip_model):
        super().__init__()
        self.num_verbs = len(verb_attributes_dict)
        self.dtype = clip_model.dtype

        # CLIP text encoder (fixed, no gradient)
        self.text_encoder = TextEncoder(clip_model)
        self.text_encoder.eval()
        for param in self.text_encoder.parameters():
            param.requires_grad = False

        # Encode and register LLM descriptions as buffers (1 time only)
        self.register_buffer('pose_embeds',
                           self._encode_attributes('pose', verb_attributes_dict, clip_model))
        self.register_buffer('contact_embeds',
                           self._encode_attributes('contact', verb_attributes_dict, clip_model))
        self.register_buffer('spatial_embeds',
                           self._encode_attributes('spatial', verb_attributes_dict, clip_model))

        print(f"[AttributeTextEncoder] Encoded {self.num_verbs} verbs × 3 attributes as fixed embeddings [512]")

    def _encode_attributes(self, attr_type, verb_attrs, clip_model):
        """Encode LLM attribute descriptions to CLIP text features (fixed)."""
        descriptions = []
        for i in range(self.num_verbs):
            desc = f"a person with {attr_type}: {verb_attrs[i][attr_type]}"
            descriptions.append(desc)

        # Tokenize
        tokenized = torch.cat([tokenize(desc) for desc in descriptions])

        with torch.no_grad():
            # CLIP text encoding
            prompts = clip_model.token_embedding(tokenized).type(self.dtype)
            prompts = prompts + clip_model.positional_embedding.type(self.dtype)
            text_features = self.text_encoder(prompts, tokenized)  # [117, 512] (CLIP ViT-B/16)
            # Normalize
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features  # [117, 512]

    def forward(self):
        """
        Return fixed attribute embeddings.

        Returns:
            Dict of fixed attribute embeddings:
            {
                'pose': [117, 512],
                'contact': [117, 512],
                'spatial': [117, 512]
            }
        """
        return {
            'pose': self.pose_embeds,
            'contact': self.contact_embeds,
            'spatial': self.spatial_embeds
        }


class AttributePromptLearner(nn.Module):
    """
    [DEPRECATED] Attribute-specific prompt learner for DAA method.

    NOTE: This class is kept for backward compatibility but is NO LONGER USED
    in the redesigned DAA. Use AttributeTextEncoder instead for fixed LLM embeddings.

    Extends PromptLearner to handle 3 attribute types (pose, contact, spatial).
    Generates separate learnable context tokens for each attribute.

    Args:
        args: Arguments containing N_CTX, CSC, etc.
        verb_attributes_dict: Dict mapping verb indices to attribute descriptions
            {0: {'verb': 'ride', 'pose': '...', 'contact': '...', 'spatial': '...'},  ...}
        clip_model: CLIP model for embedding
    """
    def __init__(self, args, verb_attributes_dict, clip_model):
        super().__init__()
        self.args = args
        self.verb_attributes = verb_attributes_dict
        self.num_verbs = len(verb_attributes_dict)

        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]

        # Context length for attributes (use same as main prompt learner)
        n_ctx = args.N_CTX

        # Separate learnable contexts for each attribute
        if args.CSC:  # Class-specific context
            print("Initializing class-specific attribute contexts")
            self.ctx_pose = nn.Parameter(torch.empty(self.num_verbs, n_ctx, ctx_dim, dtype=dtype))
            self.ctx_contact = nn.Parameter(torch.empty(self.num_verbs, n_ctx, ctx_dim, dtype=dtype))
            self.ctx_spatial = nn.Parameter(torch.empty(self.num_verbs, n_ctx, ctx_dim, dtype=dtype))
        else:
            print("Initializing generic attribute contexts")
            self.ctx_pose = nn.Parameter(torch.empty(n_ctx, ctx_dim, dtype=dtype))
            self.ctx_contact = nn.Parameter(torch.empty(n_ctx, ctx_dim, dtype=dtype))
            self.ctx_spatial = nn.Parameter(torch.empty(n_ctx, ctx_dim, dtype=dtype))

        # Initialize contexts
        nn.init.normal_(self.ctx_pose, std=0.02)
        nn.init.normal_(self.ctx_contact, std=0.02)
        nn.init.normal_(self.ctx_spatial, std=0.02)

        # Set n_ctx and dtype BEFORE calling _tokenize_attributes
        self.n_ctx = n_ctx
        self.dtype = dtype

        # Tokenize attribute descriptions for all verbs
        self.tokenized_pose = self._tokenize_attributes('pose', clip_model, dtype)
        self.tokenized_contact = self._tokenize_attributes('contact', clip_model, dtype)
        self.tokenized_spatial = self._tokenize_attributes('spatial', clip_model, dtype)

        print(f"AttributePromptLearner initialized for {self.num_verbs} verbs")

    def _tokenize_attributes(self, attr_type, clip_model, dtype):
        """Tokenize attribute descriptions for all verbs."""
        descriptions = []
        for i in range(self.num_verbs):
            # Format: "a person with {attr_type}: {description}"
            desc = f"a person with {attr_type}: {self.verb_attributes[i][attr_type]}"
            descriptions.append(desc)

        # Tokenize all descriptions
        tokenized = torch.cat([tokenize(desc) for desc in descriptions])

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized).type(dtype)

        # Extract prefix (SOS) and suffix (after context tokens, to EOS)
        prefix = embedding[:, :1, :]  # SOS token
        suffix = embedding[:, 1 + self.n_ctx:, :]  # After context, to EOS

        return {
            'tokenized': tokenized,
            'prefix': prefix,
            'suffix': suffix
        }

    def forward_attribute(self, ctx, token_dict):
        """Generate prompts for one attribute type."""
        if ctx.dim() == 2:
            # Expand to class-specific if needed
            ctx = ctx.unsqueeze(0).expand(self.num_verbs, -1, -1)

        device = ctx.device

        # Concatenate: [prefix] + [context] + [suffix]
        prompts = torch.cat([
            token_dict['prefix'].to(device),  # (num_verbs, 1, dim)
            ctx,                   # (num_verbs, n_ctx, dim)
            token_dict['suffix'].to(device)   # (num_verbs, *, dim)
        ], dim=1)

        return prompts, token_dict['tokenized']

    def forward(self):
        """
        Generate prompts for all 3 attributes.

        Returns:
            Dict with prompts and tokenized for each attribute:
            {
                'pose': {'prompts': [num_verbs, L, 512], 'tokenized': [num_verbs, L]},
                'contact': {...},
                'spatial': {...}
            }
        """
        prompts_pose, tok_pose = self.forward_attribute(self.ctx_pose, self.tokenized_pose)
        prompts_contact, tok_contact = self.forward_attribute(self.ctx_contact, self.tokenized_contact)
        prompts_spatial, tok_spatial = self.forward_attribute(self.ctx_spatial, self.tokenized_spatial)

        return {
            'pose': {'prompts': prompts_pose, 'tokenized': tok_pose},
            'contact': {'prompts': prompts_contact, 'tokenized': tok_contact},
            'spatial': {'prompts': prompts_spatial, 'tokenized': tok_spatial}
        }


class CustomCLIP(nn.Module):
    def __init__(self, args, classnames, clip_model, verb_attributes=None):
        super().__init__()
        self.args = args
        self.prompt_learner = PromptLearner(args, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts

        # NEW: Attribute text encoder (FIXED embeddings)
        self.use_attributes = hasattr(args, 'use_attributes') and args.use_attributes
        if self.use_attributes and verb_attributes is not None:
            self.attribute_text_encoder = AttributeTextEncoder(
                verb_attributes, clip_model
            )
            print("CustomCLIP: AttributeTextEncoder enabled (FIXED LLM embeddings, 768-dim)")
        else:
            self.attribute_text_encoder = None

        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

    def encode_attributes(self):
        """
        Return fixed LLM attribute embeddings.

        Returns:
            Dict of fixed attribute text features:
            {
                'pose': [117, 512],
                'contact': [117, 512],
                'spatial': [117, 512]
            }
        """
        if not self.use_attributes or self.attribute_text_encoder is None:
            return None

        return self.attribute_text_encoder()  # Returns fixed buffers

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))

        prompts = self.prompt_learner()
        tokenized_prompts = self.tokenized_prompts
        text_features = self.text_encoder(prompts, tokenized_prompts)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()
        raise ValueError
        return logits

_tokenizer = _Tokenizer()

def tokenize(texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False, return_sot=True) -> Union[torch.IntTensor, torch.LongTensor]:
    """
    Returns the tokenized representation of given input string(s)

    Parameters
    ----------
    texts : Union[str, List[str]]
        An input string or a list of input strings to tokenize

    context_length : int
        The context length to use; all CLIP models use 77 as the context length

    truncate: bool
        Whether to truncate the text in case its encoding is longer than the context length

    Returns
    -------
    A two-dimensional tensor containing the resulting tokens, shape = [number of input strings, context_length].
    We return LongTensor when torch version is <1.8.0, since older index_select requires indices to be long.
    """
    if isinstance(texts, str):
        texts = [texts]

    sot_token = _tokenizer.encoder["<|startoftext|>"]
    eot_token = _tokenizer.encoder["<|endoftext|>"]
    # all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]

    # if return_sot:
    #     all_tokens = [[sot_token] + _tokenizer.encode(text) for text in texts]
    # else:
    #     all_tokens = [_tokenizer.encode(text) + [eot_token] for text in texts]
    all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]
    if packaging.version.parse(torch.__version__) < packaging.version.parse("1.8.0"):
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    else:
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            if truncate:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
        result[i, :len(tokens)] = torch.tensor(tokens)

    return result
