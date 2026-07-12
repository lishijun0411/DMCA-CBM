import torch
from torch import nn
from torch.nn import functional as F
import timm
import clip

from .utils import FFN


DMCA_BLOCKS = [0, 1, 3, 4, 6, 7, 9, 11, 13, 14, 16, 18, 19, 21, 23]


def count_concepts(concept_list):
    return sum(len(values) for values in concept_list.values())


class DMCA(nn.Module):
    """Dynamic Multi-round Concept Activation used in the paper."""

    def __init__(self, concept_list, model_name="dinov2", config=None):
        super().__init__()
        if model_name != "dinov2":
            raise ValueError("The public DMCA implementation uses DINOv2 ViT-L/14.")
        if config is None:
            raise ValueError("config is required.")

        self.concept_list = concept_list
        self.model_name = model_name
        self.config = config
        self.selected_blocks = DMCA_BLOCKS
        self.visual_features = []
        self.hook_list = []

        device = torch.device(config.device)
        self.model = timm.create_model(
            "vit_large_patch14_dinov2.lvd142m",
            pretrained=True,
            img_size=224,
        ).float().to(device)

        # DINOv2 has no text tower. The paper uses CLIP ViT-L/14 to encode concepts.
        self.clip_model, _ = clip.load("ViT-L/14", device=device)
        self.clip_model = self.clip_model.float()
        self.tokenizer = clip.tokenize
        self.logit_scale = self.clip_model.logit_scale.exp().detach()
        for parameter in self.clip_model.parameters():
            parameter.requires_grad = False
        self.clip_model.eval()

        self.concept_token_dict = {}
        for key, values in concept_list.items():
            prompts = [f"the {key} is {concept}" for concept in values]
            tokens = self.tokenizer(prompts).to(device)
            with torch.no_grad():
                concept_features = self.clip_model.encode_text(tokens)
            self.concept_token_dict[key] = concept_features.detach()

        def hook_fn(_module, _inputs, output):
            self.visual_features.append(output)

        for block in self.model.blocks:
            self.hook_list.append(block.register_forward_hook(hook_fn))

        visual_dim = 1024
        concept_dim = 768
        num_concepts = count_concepts(concept_list)

        # Names are retained from the research implementation for checkpoint clarity.
        self.visual_tokens = nn.Parameter(nn.init.xavier_uniform_(torch.zeros(7, visual_dim)))
        self.cross_attn = nn.MultiheadAttention(visual_dim, 16, batch_first=True)
        self.ffn = FFN(visual_dim, visual_dim * 4)
        self.norm = nn.LayerNorm(visual_dim)
        self.proj = nn.Linear(visual_dim, concept_dim, bias=False)
        self.linear_proj = nn.Linear(visual_dim, concept_dim)
        self.global_update_proj = nn.Linear(1536, 512)
        self.fuse_proj = nn.Linear(1024, 512)
        self.gate_proj = nn.Linear(1024, 512)
        self.update_proj = nn.Linear(1536, concept_dim)
        self.global_gate_proj = nn.Linear(2304, concept_dim)
        self.semantic_proj = nn.Sequential(
            nn.Linear(concept_dim * len(self.selected_blocks), concept_dim),
            nn.GELU(),
            nn.LayerNorm(concept_dim),
        )
        self.cls_head = nn.Linear(num_concepts, config.num_class)
        self.query_cross_attn = nn.MultiheadAttention(512, 4, batch_first=True)

        for parameter in self.model.parameters():
            parameter.requires_grad = not config.freeze_backbone
        self.visual_tokens.requires_grad = False

    @property
    def num_concepts(self):
        return count_concepts(self.concept_list)

    def get_backbone_params(self):
        return self.model.parameters()

    def get_bridge_params(self):
        modules = [
            self.cross_attn,
            self.ffn,
            self.norm,
            self.proj,
            self.cls_head,
            self.query_cross_attn,
            self.global_gate_proj,
            self.global_update_proj,
            self.linear_proj,
            self.fuse_proj,
            self.gate_proj,
            self.update_proj,
            self.semantic_proj,
        ]
        parameters = [self.visual_tokens]
        for module in modules:
            parameters.extend(module.parameters())
        return parameters

    def forward(self, imgs):
        self.visual_features.clear()
        _ = self.model(imgs)

        batch_size = imgs.size(0)
        concept_keys = list(self.concept_token_dict.keys())
        concept_embeds = torch.cat(
            [self.concept_token_dict[key] for key in concept_keys], dim=0
        )
        concept_tokens = concept_embeds.unsqueeze(0).repeat(batch_size, 1, 1)
        query_memory = concept_tokens.clone()
        vision_memory_trace = []

        for block_index in self.selected_blocks:
            cls_token = self.visual_features[block_index][:, 0:1, :]
            patch_tokens = self.visual_features[block_index][:, 1:, :]
            visual_tokens = torch.cat([cls_token, patch_tokens], dim=1)
            visual_tokens = self.linear_proj(visual_tokens)

            query_norm = F.normalize(query_memory, dim=-1)
            visual_norm = F.normalize(visual_tokens, dim=-1)
            attention_scores = torch.bmm(query_norm, visual_norm.transpose(1, 2))
            attention_weights = F.softmax(attention_scores * 15, dim=-1)
            response = torch.bmm(attention_weights, visual_tokens)
            vision_memory_trace.append(response.clone())

            global_context = self.proj(cls_token).expand_as(query_memory)
            gate = torch.sigmoid(
                self.global_gate_proj(
                    torch.cat([response, query_memory, global_context], dim=-1)
                )
            )
            update = torch.tanh(
                self.update_proj(torch.cat([response, query_memory], dim=-1))
            )
            query_memory = gate * query_memory + (1 - gate) * update + concept_tokens

        all_visual_semantic = torch.cat(vision_memory_trace, dim=-1)
        vision_semantic = F.normalize(self.semantic_proj(all_visual_semantic), dim=-1)

        image_logits_dict = {}
        start_index = 0
        for key in concept_keys:
            concept_anchor = self.concept_token_dict[key]
            end_index = start_index + concept_anchor.size(0)
            concept_anchor = concept_anchor.repeat(batch_size, 1, 1).permute(0, 2, 1)
            image_logits_dict[key] = (
                self.logit_scale
                * vision_semantic[:, start_index:end_index, :]
                @ concept_anchor
            ).mean(1)
            start_index = end_index

        image_logits = torch.cat(
            [image_logits_dict[key] for key in concept_keys], dim=-1
        )
        cls_logits = self.cls_head(image_logits)

        loss_consistency = imgs.new_tensor(0.0)
        for index in range(1, len(vision_memory_trace)):
            loss_consistency = loss_consistency + F.mse_loss(
                vision_memory_trace[index],
                vision_memory_trace[index - 1].detach(),
            )

        return cls_logits, image_logits_dict, loss_consistency
