"""Batch-one, position-stable Parallel KV used for the paper generation protocol."""
import torch
from torch.nn import functional as F
try:
    from flash_attn import flash_attn_with_kvcache
except ImportError:
    flash_attn_with_kvcache = None
from .modeling_recurloop import attention


class ParallelKV:
    def __init__(self, model, passes=2, depth=8):
        self.model = model
        self.passes = passes
        self.depth = depth
        self.context = model.config.max_position_embeddings

    def attend(self, q, k, v):
        index = self.slot
        self.slot += 1
        if self.prefilling:
            if index == len(self.cache):
                shape = (self.passes, self.capacity, *k.shape[2:])
                self.cache.append((k.new_empty(shape), v.new_empty(shape)))
            keys, values = self.cache[index]
            keys[self.round, :k.size(1)].copy_(k[0])
            values[self.round, :v.size(1)].copy_(v[0])
            return attention(q,k,v)
        keys, values = self.cache[index]
        if flash_attn_with_kvcache is not None and q.is_cuda:
            return flash_attn_with_kvcache(q, keys, values, k=k, v=v,
                cache_seqlens=self.positions, causal=True, num_splits=1)
        p = self.position
        keys[:, p:p+1].copy_(k)
        values[:, p:p+1].copy_(v)
        return F.scaled_dot_product_attention(
            q.transpose(1, 2),
            keys[:, :p+1].transpose(1, 2),
            values[:, :p+1].transpose(1, 2),
            is_causal=False,
        ).transpose(1, 2)

    def run_trunk(self, z, noise, freq):
        self.slot = 0
        return self.model.trunk(z, noise, freq, self.depth, self.attend)

    @torch.inference_mode()
    def prefill(self, ids, max_new, update_base=0):
        self.capacity = min(self.context, 1 << (len(ids)+max_new-1).bit_length())
        if not ids or len(ids)+max_new > self.context:
            raise ValueError("Prompt and output budget must fit the checkpoint context")
        model = self.model
        dev = model.get_input_embeddings().weight.device
        tokens = torch.tensor([ids], device=dev)
        self.position = len(ids)
        self.previous_token = tokens[:, -1:]
        self.cache, self.banks, self.previous = [], [], []
        self.prefilling = True
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            e = model.get_input_embeddings()(tokens)
            template = torch.empty(1, self.context, e.shape[-1], dtype=torch.float32, device=dev)
            boundary = torch.nn.functional.pad(tokens[:, :-1].eq(1),(1,0),value=True)
            second = e
            for k in range(self.passes):
                self.round = k
                bank = model.initial(template, update_base, k)
                self.banks.append(bank)
                h = self.run_trunk(torch.stack((e,second),-2), bank[:,:len(ids)], model.base.freqs_cis[:,:len(ids)])
                if k+1 < self.passes:
                    self.previous.append(h[:, -1:].clone())
                    second = model.inject_feedback(e,torch.nn.functional.pad(h[:,:-1],(0,0,1,0)),boundary)
            return (h[:, -1] @ model.base.lm_head.weight.T).float()

    @torch.inference_mode()
    def step(self, token):
        p = self.position
        if p >= self.capacity:
            raise ValueError("Decode exceeds reserved KV capacity")
        self.prefilling = False
        self.positions = torch.full((self.passes,),p,dtype=torch.int32,device=token.device)
        with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            e = self.model.get_input_embeddings()(token.reshape(1,1))
            boundary = self.previous_token.eq(1)
            rounds = [torch.stack((e,e),-2)]
            for last in self.previous:
                second = self.model.inject_feedback(e,last,boundary)
                rounds.append(torch.stack((e,second),-2))
            noise = torch.cat([bank[:,p:p+1] for bank in self.banks])
            h = self.run_trunk(torch.cat(rounds), noise, self.model.base.freqs_cis[:,p:p+1])
            self.previous = list(h[:-1].split(1)) if self.passes > 1 else []
            self.previous_token = token.reshape(1,1)
            self.position += 1
            return (h[-1:,-1] @ self.model.base.lm_head.weight.T).float()

