from transformers import PretrainedConfig


class RecurloopConfig(PretrainedConfig):
    model_type = "recurloop"

    def __init__(self, hidden_size=1024, stage_depth=2, max_position_embeddings=2048,
                 vocab_size=32768, core_iterations=8, passes=2, norm_eps=1e-5, **kwargs):
        kwargs.setdefault("tie_word_embeddings", True)
        kwargs.setdefault("use_cache", False)
        kwargs.setdefault("bos_token_id", 0)
        kwargs.setdefault("eos_token_id", 1)
        kwargs.setdefault("pad_token_id", 2)
        super().__init__(**kwargs)
        self.hidden_size = self.n_embd = hidden_size
        self.num_attention_heads = hidden_size // 128
        self.stage_depth = stage_depth
        self.num_hidden_layers = stage_depth * 3
        self.max_position_embeddings = max_position_embeddings
        self.vocab_size = vocab_size
        self.core_iterations = core_iterations
        self.passes = passes
        self.norm_eps = norm_eps

