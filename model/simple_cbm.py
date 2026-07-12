import torch
from torch import nn
from torch.nn import functional as F
import timm
import clip

from .dmca import count_concepts


class SimpleCBM(nn.Module):
    """Static CBM baseline used by the original training entry."""

    def __init__(self, concept_list, model_name="dinov2", config=None):
        super().__init__()
        if model_name != "dinov2":
            raise ValueError("The public baseline uses DINOv2 ViT-L/14.")
        if config is None:
            raise ValueError("config is required.")

        self.concept_list = concept_list
        self.model_name = model_name
        self.config = config
        device = torch.device(config.device)

        self.model = timm.create_model(
            "vit_large_patch14_dinov2.lvd142m",
            pretrained=True,
            img_size=224,
        ).float().to(device)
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

        visual_dim = int(getattr(self.model, "num_features", 1024))
        self.image_proj = nn.Identity()
        self.concept_proj = nn.Linear(768, visual_dim, bias=False)
        self.cls_head = nn.Linear(count_concepts(concept_list), config.num_class)

        for parameter in self.model.parameters():
            parameter.requires_grad = not config.freeze_backbone

    @property
    def num_concepts(self):
        return count_concepts(self.concept_list)

    def get_backbone_params(self):
        return self.model.parameters()

    def get_bridge_params(self):
        parameters = []
        for module in [self.image_proj, self.concept_proj, self.cls_head]:
            parameters.extend(module.parameters())
        return parameters

    def forward(self, imgs):
        image_features = self.model.forward_features(imgs)
        if isinstance(image_features, dict):
            image_features = image_features.get(
                "x_norm_clstoken", image_features.get("x")
            )
        if image_features.dim() == 3:
            image_features = image_features[:, 0, :]
        elif image_features.dim() == 4:
            image_features = image_features.mean(dim=(2, 3))
        image_features = F.normalize(self.image_proj(image_features.float()), dim=-1)

        batch_size = imgs.size(0)
        image_logits_dict = {}
        for key, concept_tokens in self.concept_token_dict.items():
            concept_anchor = F.normalize(
                self.concept_proj(concept_tokens.float()), dim=-1
            )
            concept_anchor = concept_anchor.repeat(batch_size, 1, 1).permute(0, 2, 1)
            image_logits_dict[key] = (
                self.logit_scale * image_features.unsqueeze(1) @ concept_anchor
            ).squeeze(1)

        image_logits = torch.cat(list(image_logits_dict.values()), dim=-1)
        cls_logits = self.cls_head(image_logits)
        return cls_logits, image_logits_dict, imgs.new_tensor(0.0)
