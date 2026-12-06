"""SAC bất đối xứng: actor chỉ thấy `obs` (thứ robot thật đo được), critic thấy thêm `priv` (thông tin mô phỏng).
Critic chỉ dùng khi huấn luyện để ước lượng giá trị, nên cho nó "biết nhiều hơn" là hợp lệ và giúp học ổn định hơn."""
import torch as th
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.sac.policies import Actor, ContinuousCritic, SACPolicy


class ActorExtractor(BaseFeaturesExtractor):
    def __init__(self, space: spaces.Dict):
        super().__init__(space, features_dim=space["obs"].shape[0])

    def forward(self, x):
        return x["obs"]


class CriticExtractor(BaseFeaturesExtractor):
    def __init__(self, space: spaces.Dict):
        super().__init__(space, features_dim=space["obs"].shape[0] + space["priv"].shape[0])

    def forward(self, x):
        return th.cat([x["obs"], x["priv"]], dim=1)


class AsymSACPolicy(SACPolicy):
    """Dùng với share_features_extractor=False. Hai extractor riêng cho actor và critic."""

    def make_actor(self, features_extractor=None) -> Actor:
        kw = self._update_features_extractor(self.actor_kwargs, ActorExtractor(self.observation_space))
        return Actor(**kw).to(self.device)

    def make_critic(self, features_extractor=None) -> ContinuousCritic:
        kw = self._update_features_extractor(self.critic_kwargs, CriticExtractor(self.observation_space))
        return ContinuousCritic(**kw).to(self.device)
