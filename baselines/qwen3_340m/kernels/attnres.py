"""NeMo/nanochat fused block-history attention, using the existing depth queries."""
import torch
from .attnres_triton import attn_res_fwd_triton, attn_res_bwd_triton


class DepthMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prefix, history, ones, query):
        prefix=prefix.contiguous()
        out, stats=attn_res_fwd_triton(prefix,history,ones,query,torch.finfo(torch.float32).eps)
        ctx.save_for_backward(prefix,history,ones,query,stats)
        return out

    @staticmethod
    def backward(ctx, grad):
        prefix,history,ones,query,stats=ctx.saved_tensors
        dp,dh,dq=attn_res_bwd_triton(prefix,history,ones,query,grad.contiguous(),stats)
        return dp,dh,None,dq.to(query.dtype)
