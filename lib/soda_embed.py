import torch
from typing import List
from transformers import AutoTokenizer, AutoConfig, AutoModel
from .soda_twin import Twin


INITIAL_PRETRAINED_MODEL = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
PRETRAINED_BARLOW = "EMBO/soda-embed"


class SodaEmbed:

    def __init__(
        self,
        pretrained_barlow: str = PRETRAINED_BARLOW,
        initial_pretrained_model: str = INITIAL_PRETRAINED_MODEL,
        normalize: bool = True,
        max_token_length: int = 512,
    ):
        super().__init__()
        torch.cuda.empty_cache()
        self.tokenizer = AutoTokenizer.from_pretrained(initial_pretrained_model)
        twin_model: Twin = Twin.from_pretrained(pretrained_barlow)  # this is still clunky, the full initial pretarined model is first loaded and then the Twin weights initiailized
        self.encoder = twin_model.get_encoder()
        self.device = None
        if torch.cuda.is_available():
            self.device = 'cuda'
        elif torch.mps.is_available():
            self.device = 'mps'

        self.encoder = self.encoder.to(self.device)
        self.encoder.eval()
        # freeze the parameters
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.seq_len = max_token_length  # TODO: This should be read from the model?
        self.normalize = normalize

    def __call__(self, inputs: List[str]) -> torch.Tensor:
        tokenized = self.tokenizer(
            inputs,
            return_tensors="pt",
            padding="max_length",
            max_length=self.seq_len,
            truncation=True
        )
        if self.device is not None:
            # move tokenized to the appropriate device
            tokenized = {k: v.to(self.device) for k, v in tokenized.items()}
        with torch.no_grad():
            outputs = self.encoder(**tokenized)
            representation = outputs.representation
            if self.normalize:
                representation = torch.nn.functional.normalize(representation)  # normalize embddings to unit length
        representation = representation.cpu()
        return representation
