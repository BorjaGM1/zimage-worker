"""Real-valued RoPE monkeypatch for Z-Image Turbo (diffusers 0.38 transformer_z_image).

The stock RoPE rotates q/k with COMPLEX tensors:
    x = view_as_complex(x_in.reshape(..., -1, 2));  x_out = view_as_real(x * freqs_cis)
TorchInductor cannot codegen complex ops -> graph breaks -> torch.compile(fullgraph=True)
fails and max-autotune thrashes (diffusers #12668).

This replaces the complex path with the mathematically IDENTICAL real cos/sin rotation:
    (a + bi)(c + di) = (ac - bd) + (ad + bc)i
storing freqs as real (cos, sin) instead of polar-complex. No quality change (same math);
only the codegen-friendliness changes. call apply() before loading/compiling.
"""
import torch
from diffusers.models.transformers import transformer_z_image as Z

_dispatch = Z.dispatch_attention_fn


@staticmethod
def _precompute_real(dim, end, theta: float = 256.0):
    # returns list of real tensors [end_i, dim_i//2, 2] holding (cos, sin) == polar(1, freqs)
    with torch.device("cpu"):
        out = []
        for d, e in zip(dim, end):
            freqs = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
            timestep = torch.arange(e, dtype=torch.float64)
            freqs = torch.outer(timestep, freqs).float()  # [e, d//2]
            out.append(torch.stack([torch.cos(freqs), torch.sin(freqs)], dim=-1))  # [e, d//2, 2]
        return out


def _rope_call_real(self, ids):
    assert ids.ndim == 2 and ids.shape[-1] == len(self.axes_dims)
    device = ids.device
    if self.freqs_cis is None:
        self.freqs_cis = [f.to(device) for f in self.precompute_freqs_cis(self.axes_dims, self.axes_lens, theta=self.theta)]
    elif self.freqs_cis[0].device != device:
        self.freqs_cis = [f.to(device) for f in self.freqs_cis]
    result = [self.freqs_cis[i][ids[:, i]] for i in range(len(self.axes_dims))]  # each [N, d_i//2, 2]
    return torch.cat(result, dim=-2)  # [N, sum(d_i//2), 2]  (== [N, 64, 2])


def apply_rotary_real(x_in, freqs_cis):
    # freqs_cis: [..., D2, 2] real (cos,sin);  x_in: [batch, seq, heads, 2*D2]
    cos = freqs_cis[..., 0].unsqueeze(2)  # [batch, seq, 1, D2]
    sin = freqs_cis[..., 1].unsqueeze(2)
    x = x_in.float().reshape(*x_in.shape[:-1], -1, 2)  # [batch, seq, heads, D2, 2]
    x_re, x_im = x[..., 0], x[..., 1]
    out_re = x_re * cos - x_im * sin
    out_im = x_re * sin + x_im * cos
    return torch.stack([out_re, out_im], dim=-1).flatten(3).type_as(x_in)


def _proc_call_real(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, freqs_cis=None):
    query = attn.to_q(hidden_states)
    key = attn.to_k(hidden_states)
    value = attn.to_v(hidden_states)
    query = query.unflatten(-1, (attn.heads, -1))
    key = key.unflatten(-1, (attn.heads, -1))
    value = value.unflatten(-1, (attn.heads, -1))
    if attn.norm_q is not None:
        query = attn.norm_q(query)
    if attn.norm_k is not None:
        key = attn.norm_k(key)
    if freqs_cis is not None:
        query = apply_rotary_real(query, freqs_cis)
        key = apply_rotary_real(key, freqs_cis)
    dtype = query.dtype
    query, key = query.to(dtype), key.to(dtype)
    if attention_mask is not None and attention_mask.ndim == 2:
        attention_mask = attention_mask[:, None, None, :]
    hidden_states = _dispatch(
        query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False,
        backend=self._attention_backend, parallel_config=self._parallel_config,
    )
    hidden_states = hidden_states.flatten(2, 3).to(dtype)
    output = attn.to_out[0](hidden_states)
    if len(attn.to_out) > 1:
        output = attn.to_out[1](output)
    return output


def apply():
    Z.RopeEmbedder.precompute_freqs_cis = _precompute_real
    Z.RopeEmbedder.__call__ = _rope_call_real
    Z.ZSingleStreamAttnProcessor.__call__ = _proc_call_real
