from dataclasses import dataclass
from typing import Tuple, List, Dict, Union, Any, Optional
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist
from transformers import (
    AutoModel, AutoConfig,
    PreTrainedModel,
    BertConfig,
    BartConfig,
    RobertaConfig,
    T5Config,
)
from transformers.configuration_utils import PretrainedConfig

from transformers.modeling_outputs import BaseModelOutputWithPooling
import logging
logging.basicConfig(format='%(levelname)s:%(message)s', level=logging.INFO)


def off_diagonal(x):
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()
    # return x - torch.diag_embed(x.diagonal())


class LatentConfig(PretrainedConfig):
    keys_to_ignore_at_inference = ['supp_data']


class BertLatentConfig(BertConfig, LatentConfig):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class T5LatentConfig(T5Config, LatentConfig):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class RobertaLatentConfig(RobertaConfig, LatentConfig):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class BartLatentConfig(BartConfig, LatentConfig):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class TwinConfig(LatentConfig):

    def __init__(
        self,
        twin_loss: str = "dot_loss+contrast_loss",
        loss_coeff: Dict[str, float] = {
            "mse_loss": 1.0,
            "cosine_loss": 1.0, 
            "dot_loss": 1.0, 
            "std_loss": 1.0, 
            "cov_loss": 1.0, 
            "cov_xy_loss": 1.0, 
            "diag_xy_loss": 1.0, 
            "contrast_loss": 1.0,
        },
        pretrained: str = "",
        **kwargs
    ):
        super().__init__(**kwargs)
        assert all([
            loss in ["mse_loss", "cosine_loss", "dot_loss", "std_loss", "cov_loss", "cov_xy_loss", "diag_xy_loss", "contrast_loss"]
            for loss in twin_loss.split('+')
        ]), f"losses in config.twin_loss must be one of mse_loss, cosine_loss, dot_loss, std_loss, cov_loss, contrast_loss: {twin_loss.split('+')}"
        self.twin_loss = twin_loss.split('+')
        # wrap encoder in LatentEncoder
        # In this case, the same pretrained encoder is shared by both LatentEncoders
        # In the future, it could be different models, with different max_seq_length for example.
        # and each LatentEncoder could have its own additional layers that woudl be trained independently.
        self.pretrained = pretrained
        self.loss_coeff = loss_coeff


class BertTwinConfig(BertLatentConfig, TwinConfig):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class T5TwinConfig(T5LatentConfig, TwinConfig):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class RobertaTwinConfig(RobertaLatentConfig, TwinConfig):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class BartTwinConfig(BartLatentConfig, TwinConfig):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)


@dataclass
class LatentEncoderOutput(BaseModelOutputWithPooling):
    # redefine them to preserve order
    loss: Optional[torch.FloatTensor] = None
    last_hidden_state: Optional[torch.FloatTensor] = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions = None
    latent_variable: Optional[torch.Tensor] = None
    representation: Optional[torch.Tensor] = None
    # inherited
    # last_hidden_state: torch.FloatTensor = None
    # hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    # attentions: Optional[Tuple[torch.FloatTensor]] = None


@dataclass
class TwinOutput(LatentEncoderOutput):
    loss: Optional[torch.FloatTensor] = None
    last_hidden_state: Optional[List[Tuple[torch.FloatTensor]]] = None
    representations: Optional[List[torch.FloatTensor]] = None
    latent_variable: Optional[List[torch.FloatTensor]] = None
    supp_data: Optional[Dict[str, torch.FloatTensor]] = None
    # hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    # attentions: Optional[Tuple[torch.FloatTensor]] = None


# copied from transformers.modeling_bert.BertPooler
class Pooler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.d_model, config.d_model)
        # self.bn = nn.BatchNorm1d(config.d_model)
        self.activation = nn.Tanh()
        # self.activation = nn.GELU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # We "pool" the model by simply taking the hidden state corresponding
        # to the first token.
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        pooled_output = self.activation(pooled_output)
        return pooled_output


class MLP(nn.Module):
    def __init__(self, num_layer: int, N: int, expansion: int = 2):
        super().__init__()
        self.N = N
        m = []
        in_dim = self.N
        out_dim = self.N * expansion
        for i in range(num_layer):
            m.append(nn.Linear(in_dim, out_dim))
            m.append(nn.BatchNorm1d(out_dim))  # nn.LayerNorm(self.N)? before or after activation?
            m.append(nn.GELU())
            in_dim = out_dim
            out_dim = expansion * out_dim
        m.append(nn.Linear(self.N * (expansion**num_layer), self.N))
        m.append(nn.Tanh()) # nn.GELU()?
        self.model = nn.Sequential(*m)

    def forward(self, x):
        y = x.view(-1, self.N)
        y = self.model(y)
        y = y.view_as(x)
        return y


class LatentEncoder(PreTrainedModel):
    def __init__(
        self,
        pretrained_encoder,
        config: LatentConfig
    ):
        super().__init__(config)
        self.config = config
        self.model = pretrained_encoder
        if self.config.model_type in ["bart", "t5"]:
            self.d_encoder = self.model.config.d_model
            self.pooler = Pooler(self.model.config)
        elif self.config.model_type in ["bert", "roberta"]:
            self.d_encoder = self.model.config.hidden_size
        else:
            raise ValueError(f"Unknown model type {self.config.model_type}")
        # if latent is compressed, it could be smaller than the encoder dimension
        self.z_dim = self.d_encoder
        # own layers
        # in the case of VICReg, we may not need normalization since loss drives to unit std dev?
        self.norm_z = nn.LayerNorm(self.z_dim, elementwise_affine=False)
        # we could add an MLP here to project into a latent variable z
        # self.mlp = MLP(2, self.z_dim, expansion=2)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        **kwargs,
        # head_mask=None,
        # inputs_embeds=None,
        # output_attentions=None,
        # output_hidden_states=None,
        # return_dict=None,
    ) -> LatentEncoderOutput:
        # encoder
        encoder_outputs = self.model(input_ids, attention_mask=attention_mask, **kwargs)
        if self.config.model_type in ["bart", "t5"]:
            pooled_output = self.pooler(encoder_outputs.last_hidden_state)
        elif self.config.model_type in ["bert", "roberta"]:
            pooled_output = encoder_outputs.pooler_output
        else:
            raise ValueError(f"Unknown model type {self.config.model_type}")
        representation = self.norm_z(pooled_output)  # pooled_output  # 
        # we could add a mlp here to compute latent variable z or compress it
        # z = self.mlp(pooled_output)
        z = representation  # now a bit trivial again...
        # currently we do not use the loss but it is returned for consistency
        loss = torch.tensor(0, dtype=torch.float)
        loss.requires_grad_(True)
        if torch.cuda.is_available():
            loss = loss.cuda()

        return LatentEncoderOutput(
            loss=loss,
            last_hidden_state=encoder_outputs.last_hidden_state,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
            latent_variable=z,
            representation=representation,
        )


class MyPreTrainedModel(PreTrainedModel):

    """A bit of an unfortunate consequence of encoding twin examples as list
    instead of using an additional dimension of a tensor is that the PreTrainedModel
    class needs to be modified in the obscure method estimate_tokens() called by the 
    equally obscure floating_point_ops(). Using PreTrainedModel as base class is useful
    to be able to load model with from_pretrained().
    """

    def estimate_tokens(self, input_dict: Dict[str, Union[torch.Tensor, Any]]) -> int:
        """
        Helper function to estimate the total number of tokens from the model inputs.

        Args:
            inputs (`dict`): The model inputs.

        Returns:
            `int`: The total number of tokens.
        """
        if self.main_input_name in input_dict:
            return input_dict[self.main_input_name][0].numel() + input_dict[self.main_input_name][1].numel()
        else:
            logger.warn(
                "Could not estimate the number of tokens of the input, floating-point operations will not be computed"
            )
            return 0

    def floating_point_ops(
        self, input_dict: Dict[str, Union[torch.Tensor, Any]], exclude_embeddings: bool = True
    ) -> int:
        # For models that inherit from [`PreTrainedModel`], uses that method to compute the number of
        #     floating point operations for every backward + forward pass. If using another model, either implement such a
        #     method in the model or subclass and override this method.

        """
        Get number of (optionally, non-embeddings) floating-point operations for the forward and backward passes of a
        batch with this transformer model. Default approximation neglects the quadratic dependency on the number of
        tokens (valid if `12 * d_model << sequence_length`) as laid out in [this paper](https://arxiv.org/pdf/2001.08361.pdf) section 2.1. Should be overridden for transformers with parameter
        re-use e.g. Albert or Universal Transformers, or if doing long-range modeling with very high sequence lengths.

        Args:
            batch_size (`int`):
                The batch size for the forward pass.

            sequence_length (`int`):
                The number of tokens in each line of the batch.

            exclude_embeddings (`bool`, *optional*, defaults to `True`):
                Whether or not to count embedding and softmax operations.

        Returns:
            `int`: The number of floating-point operations.
        """

        return 6 * self.estimate_tokens(input_dict) * self.num_parameters(exclude_embeddings=exclude_embeddings)


class Twin(MyPreTrainedModel):

    config_class = TwinConfig  # needs to be updated by constructor depending on the model type
    load_pretrained_weights = True  # load pretrained weights by default

    def __init__(
        self,
        config: TwinConfig,
    ):
        super().__init__(config)
        self.config = config
        self.config_class = self.get_config_class(self.config)
        self.encoders = nn.ModuleList(self._get_pretrained_encoders(self.config.pretrained))

    @staticmethod
    def get_config_class(config):
        if config.model_type == 'bert':
            config_class = BertTwinConfig
        elif config.model_type == 'roberta':
            config_class = RobertaTwinConfig
        elif config.model_type == 't5':
            config_class = T5TwinConfig
        elif config.model_type == 'bart':
            config_class = BartTwinConfig
        else:
            raise ValueError(f"Model type {config.model_type} not supported.")
        return config_class

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        # PretrainedModel.from_pretrained() intialize the model first without weigthts
        # and then loads the weights from the pretrained model.
        # Before calling from_pretrained(), we set load_pretrained_weights to False
        # so that when Twin is initialized, Twin()._get_pretrained_encoders does  not waste time 
        # loading the weights of the AutoModel for nothing 
        # We preload config and use it to set cls.config_class
        # so that cls.config_class.from_pretrained() works in super().from_pretrained()
        # otherwise there is a mismatch between cls.config_class and the config loaded from pretrained
        cls.load_pretrained_weights = False
        auto_config = AutoConfig.from_pretrained(*args, **kwargs)
        cls.config_class = cls.get_config_class(auto_config)
        return super().from_pretrained(*args, config=auto_config, **kwargs)

    def _get_pretrained_encoders(self, pretrained: str, *args, **kwargs) -> List[LatentEncoder]:
        if self.load_pretrained_weights:
            model = AutoModel.from_pretrained(pretrained, *args, **kwargs)
        else:  # this happens when from_pretrained() is called
            auto_config = AutoConfig.from_pretrained(pretrained, *args, **kwargs)
            # TODO! consider loading quantized
            # model model = AutoModel.from_pretrained(pretrained, load_in_8bit=True)
            model = AutoModel.from_config(auto_config, *args, **kwargs)  # this will initialize the model without loading weights
        if self.config.model_type in ["bart", "t5"]:
            encoder = model.get_encoder()
        elif self.config.model_type in ["bert", "roberta"]:
            encoder = model
        else:
            raise ValueError(f"Unknown model type in config {self.config}")
        encoders = [
            LatentEncoder(encoder, self.config),
            LatentEncoder(encoder, self.config),
        ]
        return encoders

    def get_encoder(self, idx: int = 0) -> nn.Module:
        return self.encoders[idx]

    def forward(
        self,
        input_ids: Optional[List[torch.Tensor]] = None,
        attention_mask: Optional[List[torch.Tensor]] = None,
        **kwargs
    ):
        # note that we share a single model for both twin encoders,
        # this should be fine when backpropagating the gradients
        # see https://discuss.pytorch.org/t/multiple-model-forward-followed-by-one-loss-backward/20868
        # https://stackoverflow.com/questions/73979121/how-to-do-multiple-forward-pass-and-one-backward-pass-pytorch
        outputs: List[LatentEncoderOutput] = [
            self.encoders[i](input_ids=input_ids[i], attention_mask=attention_mask[i], **kwargs)
            for i in [0, 1]
        ]
        last_hidden_state = [out.last_hidden_state for out in outputs]
        representations = [out.representation for out in outputs]

        (
            loss, 
            mse_loss, cosine_loss, dot_loss, 
            std_loss, cov_loss,
            cov_xy_loss, diag_xy_loss, 
            contrast_loss,
            cov_x, cov_y, cov_xy, correl
        ) = self.all_losses(outputs)
        supp_data = {
            "loss_mse": mse_loss,
            "loss_cosine": cosine_loss,
            "loss_dot": dot_loss,
            "loss_std": std_loss,
            "loss_cov": cov_loss,
            "loss_cov_xy": cov_xy_loss,
            "loss_diag_xy": diag_xy_loss,
            "loss_contrast": contrast_loss,
            "img_cov_x": cov_x.unsqueeze(0),  # 0 x batch_size x batch_size; need to set --dataloader_drop_last=True to avoid problems when concatenating supp data in trainer
            "img_cov_y": cov_y.unsqueeze(0),  # 0 x batch_size x batch_size; need to set --dataloader_drop_last=True to avoid problems when concatenating supp data in trainer
            "img_cov_xy": cov_xy.unsqueeze(0),  # 0 x batch_size x batch_size; need to set --dataloader_drop_last=True to avoid problems when concatenating supp data in trainer
            "img_correl": correl.unsqueeze(0),  # 0 x batch_size x batch_size; need to set --dataloader_drop_last=True to avoid problems when concatenating supp data in trainer
        }
        return TwinOutput(
            loss=loss,
            last_hidden_state=last_hidden_state,
            representations=representations,
            supp_data=supp_data
        )

    def all_losses(self, outputs: List[LatentEncoderOutput]):
        z = [out.latent_variable for out in outputs]
        (
            mse_loss, cosine_loss, dot_loss, 
            std_loss, cov_loss,
            cov_xy_loss, diag_xy_loss, 
            contrast_loss,
            cov_x, cov_y, cov_xy, correl
        ) = self.vicreg_losses(z)
        # in case the encoders had their own losses, we sum them up
        losses = torch.stack([out.loss for out in outputs])
        loss = losses.sum()
        # pick the loss comb we want
        if 'mse_loss' in self.config.twin_loss:
            loss = loss + self.config.loss_coeff["mse_loss"] * mse_loss
        if 'dot_loss' in self.config.twin_loss:
            loss = loss + self.config.loss_coeff["dot_loss"] * dot_loss
        if 'cosine_loss' in self.config.twin_loss:
            loss = loss + self.config.loss_coeff["cosine_loss"] * cosine_loss
        if 'std_loss' in self.config.twin_loss:
            loss = loss + self.config.loss_coeff["std_loss"] * std_loss
        if 'cov_loss' in self.config.twin_loss:
            loss = loss + self.config.loss_coeff["cov_loss"] * cov_loss
        if 'cov_xy_loss' in self.config.twin_loss:
            loss = loss + self.config.loss_coeff["cov_xy_loss"] * cov_xy_loss
        if 'diag_xy_loss' in self.config.twin_loss:
            loss = loss + self.config.loss_coeff["diag_xy_loss"] * diag_xy_loss
        if 'contrast_loss' in self.config.twin_loss:
            loss = loss + self.config.loss_coeff["contrast_loss"] * contrast_loss
        return (
            loss, 
            mse_loss, cosine_loss, dot_loss, 
            std_loss, cov_loss,
            cov_xy_loss, diag_xy_loss, 
            contrast_loss,
            cov_x, cov_y, cov_xy, correl
        )

    def vicreg_losses(self, z: List[torch.Tensor]):
        # adapted from https://github.com/facebookresearch/vicreg/
        assert len(z) == 2, f"for the moment, this works only on twin pairs; here {len(z)} != 2"
        assert z[0].size() == z[1].size(), "z dims have to be equal for square covariance and correlation matrices"

        x, y = z

        batch_size, z_dim = x.size()

        mse_loss = F.mse_loss(x, y)
        cosine_loss = 1 - F.cosine_similarity(x, y, dim=1).mean()

        # this could be important...
        # x = torch.cat(FullGatherLayer.apply(x), dim=0)
        # y = torch.cat(FullGatherLayer.apply(y), dim=0)
        # or this...
        # x = comm.gather(x)
        # y = comm.gather(y)

        # when no LayerNorm then substract mean
        # x = x - x.mean(dim=0)
        # y = y - y.mean(dim=0)

        std_x = torch.sqrt(x.var(dim=0) + 0.0001)
        std_y = torch.sqrt(y.var(dim=0) + 0.0001)
        std_loss = (
            torch.mean(F.relu(1 - std_x)) + torch.mean(F.relu(1 - std_y))
        ) / 2
        
        #TODO add sparsity loss as an option for many feature sparse embeddings
        # L1 norm on x and y
        # sparsity_loss = torch.mean(torch.abs(x)) + torch.mean(torch.abs(y))

        xTx = (x.T @ x) / (batch_size - 1)
        yTy = (y.T @ y) / (batch_size - 1)
        xTx_diag = xTx.diagonal()
        yTy_diag = yTy.diagonal()
        xTx_off_diag = xTx - torch.diag_embed(xTx_diag)
        yTy_off_diag = yTy - torch.diag_embed(yTy_diag)
        cov_loss = ((xTx_off_diag ** 2) + (yTy_off_diag ** 2)) / 2
        cov_loss = cov_loss.sum() / z_dim ** 2  # changed from z_dim

        xTy = (x.T @ y) / (batch_size - 1)
        xTy_diag = xTy.diagonal()
        xTy_off_diag = xTy - torch.diag_embed(xTy_diag)
        diag_xy_loss = (xTy_diag - 1.0) ** 2
        diag_xy_loss = diag_xy_loss.sum() / z_dim
        cov_xy_loss = xTy_off_diag ** 2
        cov_xy_loss = cov_xy_loss.sum() / (z_dim ** 2)

        xyT = (x @ y.T) / (z_dim - 1)
        xyT_diag = xyT.diagonal()
        xyT_off_diag = xyT - torch.diag_embed(xyT_diag)
        dot_loss = (xyT_diag - 1.0) ** 2
        dot_loss = dot_loss.sum() / batch_size
        contrast_loss = xyT_off_diag ** 2
        contrast_loss = contrast_loss.sum() / (batch_size ** 2)

        return (
            mse_loss, cosine_loss, dot_loss, 
            std_loss, cov_loss,
            cov_xy_loss, diag_xy_loss, 
            contrast_loss,
            xTx, yTy, xTy, xyT
        )


# # from https://github.com/facebookresearch/vicreg/blob/main/main_vicreg.py
class FullGatherLayer(torch.autograd.Function):
    """
    Gather tensors from all process and support backward propagation
    for the gradients across processes.
    """

    @staticmethod
    def forward(ctx, x):
        output = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(output, x)
        return tuple(output)

    @staticmethod
    def backward(ctx, *grads):
        all_gradients = torch.stack(grads)
        dist.all_reduce(all_gradients)
        return all_gradients[dist.get_rank()]