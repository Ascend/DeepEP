"""EP32 E640 S0 packTail layout, shared by both test batch sizes."""
import numpy as np


def bundle(weight, metadata, up):
    """Interleave gate/up columns, including all K64 parameters and FIX coefficients."""
    from .liquid_quant import pair_k32_planes

    e, n, half = weight.shape
    k = half * 2
    if (n,k) != ((3072,4096) if up else (4096,1536)) or metadata.shape != (e,n,k//64,2):
        raise ValueError("Expected E640 up/down packed weights and K64 metadata")
    if metadata.dtype != np.uint8:
        raise ValueError("Expected uint8 metadata")
    index = np.arange(n)
    if up:
        index = index.reshape(2,-1,128).transpose(1,0,2).ravel()
    planes = pair_k32_planes(np.ascontiguousarray(weight[:,index]))
    nz = planes.reshape(e,n,-1,16).swapaxes(1,2)
    records = np.empty((e,n//256,k//128,17408), np.uint8)
    records[...,:16384] = nz.reshape(e,n//256,k//128,16384)
    source = metadata.reshape(e,-1)
    stripes = source[:,:k//256*6*n].reshape(e,k//256,3,n,2)
    steps = stripes[:,:,0].transpose(0,1,3,2).reshape(e,k//128,n)[:,:,index]
    steps = steps.reshape(e,k//128,n//256,256).transpose(0,2,1,3)
    minimum = stripes[:,:,1:].reshape(e,k//128,n,2)[:,:,index]
    params = records[...,16384:].reshape(e,n//256,k//128,2,256,2)
    params[:,:,:,0,:,0] = (steps & 15)+1
    params[:,:,:,0,:,1] = (steps >> 4)+1
    params[:,:,:,1] = minimum.reshape(e,k//128,n//256,256,2).transpose(0,2,1,3,4)
    # Preserve scale strides in the host ABI. Only the trailing FIX table is consumed.
    meta = np.zeros_like(metadata, order="C")
    meta.reshape(e,-1)[:,-8*n:] = source[:,-8*n:].reshape(e,n,8)[:,index].reshape(e,-1)
    return records.reshape(e,n,-1),meta


def prepare(pairs):
    import torch
    from .liquid_quant import LiquidProjections
    result = []
    for i,(w,s) in enumerate(pairs):
        data,meta = bundle(w,s,i==0)
        result.append((torch.from_numpy(data).npu(),torch.from_numpy(meta).npu().view(torch.float8_e8m0fnu)))
    return LiquidProjections(*result, shared=False)
