import math

import torch
from torch import nn
from torch.distributions import Categorical


def _build_2d_sincos_pos_embed(grid_h: int, grid_w: int, embed_dim: int) -> torch.Tensor:
    """Create a (1, grid_h * grid_w, embed_dim) 2D sin-cos positional embedding."""
    if embed_dim % 4 != 0:
        raise ValueError("embed_dim must be divisible by 4 for 2D sin-cos embeddings")
    half_dim = embed_dim // 2
    quarter_dim = embed_dim // 4

    omega = torch.arange(quarter_dim, dtype=torch.float32) / quarter_dim
    omega = 1.0 / (10000.0 ** omega)

    y_pos = torch.arange(grid_h, dtype=torch.float32)
    x_pos = torch.arange(grid_w, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(y_pos, x_pos, indexing="ij")

    out_y = grid_y.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = grid_x.reshape(-1, 1) * omega.unsqueeze(0)
    emb_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=1)
    emb_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=1)
    pos_embed = torch.cat([emb_y, emb_x], dim=1)
    assert pos_embed.shape == (grid_h * grid_w, half_dim * 2)
    return pos_embed.unsqueeze(0)


def _init_linear(module: nn.Module, gain: float = math.sqrt(2.0)):
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ViTBackbone(nn.Module):
    """Hybrid CNN-stem Vision Transformer that preserves 2D spatial layout."""

    def __init__(
        self,
        image_size: int = 84,
        in_channels: int = 4,
        embed_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        token_out_dim: int = 16,
        feature_dim: int = 256,
    ):
        super().__init__()
        self.input_shape = (in_channels, image_size, image_size)
        self.feature_dim = feature_dim

        # Three overlapping convolutions extract local features
        # and produces a 7x7 spatial token grid for 84x84 inputs.
        self.patch_stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.GELU(),
            nn.Conv2d(64, embed_dim, kernel_size=3, stride=1),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, image_size, image_size)
            stem_out = self.patch_stem(dummy)
            grid_h, grid_w = stem_out.shape[2], stem_out.shape[3]
        self.num_patches = grid_h * grid_w

        self.position_embedding = nn.Parameter(
            _build_2d_sincos_pos_embed(grid_h, grid_w, embed_dim)
        )

        # Use pre-normalization before self-attention and the feed-forward block.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.final_norm = nn.LayerNorm(embed_dim)

        # Preserve every token's spatial slot instead of global average pooling.
        self.token_reduce = nn.Linear(embed_dim, token_out_dim)
        self.spatial_proj = nn.Sequential(
            nn.Linear(self.num_patches * token_out_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
        )

        self.patch_stem.apply(lambda m: _init_linear(m, gain=math.sqrt(2.0)))
        _init_linear(self.token_reduce, gain=math.sqrt(2.0))
        self.spatial_proj.apply(lambda m: _init_linear(m, gain=math.sqrt(2.0)))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Accept (B, C, H, W) pixels in [0, 255] and return (B, feature_dim)."""
        if obs.ndim != 4 or obs.shape[1:] != self.input_shape:
            raise ValueError(
                f"Expected batched observations with sample shape {self.input_shape}, "
                f"got tensor shape {tuple(obs.shape)}"
            )

        pixels = obs.to(dtype=self.patch_stem[0].weight.dtype) / 255.0
        patches = self.patch_stem(pixels)
        # (B, embed_dim, grid_h, grid_w) -> (B, num_patches, embed_dim)
        tokens = patches.flatten(2).transpose(1, 2)
        tokens = self.encoder(tokens + self.position_embedding)
        tokens = self.final_norm(tokens)
        spatial = self.token_reduce(tokens).flatten(1)
        return self.spatial_proj(spatial)


class Actor(nn.Module):
    """Map spatial ViT features to one logit per discrete action."""

    def __init__(self, num_actions: int, input_dim_size: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(input_dim_size, 128)
        self.act = nn.GELU()
        self.head = nn.Linear(128, num_actions)
        _init_linear(self.fc1, gain=math.sqrt(2.0))
        _init_linear(self.head, gain=0.05)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(self.act(self.fc1(features)))


class Critic(nn.Module):
    """Estimate one state value per observation."""

    def __init__(self, input_dim_size: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(input_dim_size, 128)
        self.act = nn.GELU()
        self.head = nn.Linear(128, 1)
        _init_linear(self.fc1, gain=math.sqrt(2.0))
        _init_linear(self.head, gain=1.0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(self.act(self.fc1(features))).squeeze(-1)


class ActorCritic(nn.Module):
    """Share one spatial-preserving ViT backbone between Actor and Critic heads."""

    def __init__(
        self,
        num_actions: int,
        image_size: int = 84,
        in_channels: int = 4,
        embed_dim: int = 128,
        feature_dim: int = 256,
    ):
        super().__init__()
        self.backbone = ViTBackbone(
            image_size=image_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            feature_dim=feature_dim,
        )
        self.actor = Actor(num_actions, input_dim_size=feature_dim)
        self.critic = Critic(input_dim_size=feature_dim)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Return state values (B,)."""
        return self.critic(self.backbone(obs))

    def forward(self, obs: torch.Tensor):
        """Return action logits (B, num_actions) and state values (B,)."""
        features = self.backbone(obs)
        return self.actor(features), self.critic(features)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        """Sample an action or score a stored action; return action, log prob, entropy, value."""
        logits, value = self(obs)
        distribution = Categorical(logits=logits)
        if action is None:
            action = distribution.sample()
        elif action.shape != value.shape:
            raise ValueError(
                f"Expected actions with shape {tuple(value.shape)}, got {tuple(action.shape)}"
            )
        return action, distribution.log_prob(action), distribution.entropy(), value
