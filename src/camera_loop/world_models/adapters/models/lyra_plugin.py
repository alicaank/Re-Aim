"""Re-Aim hooks for the released Lyra-2 inference (lyra2 env).

Runs lyra2_custom_traj_inference unchanged except for:
  * camera feedback (REAIM_LYRA_ARM json, key name): before each autoregressive chunk the generated prefix is measured
    by the external DA3 observer; 'correction' / 'correction_gain' re-aim the next chunk's camera commands so that they
    rejoin the planned path (gain compensation for 'correction_gain'); 'baseline' only measures, Lyra's memory always
    keeps its native commanded labels;
  * the anchor depth scale fix (anchor_scale.calibrate_lyra) and a precomputed UMT5 caption cache (lyra_captions.py);
  * casting the offloaded network to its own dtype (REAIM_LYRA_BF16=1) to fit host RAM.
Events are logged to <output_path>/reaim_arm.json and reaim_events.jsonl.
"""
import json, os, sys
import numpy as np, torch

from lyra_2._src.inference import lyra2_ar_inference as ARI
from lyra_2._ext.imaginaire.utils import log

ARM = dict(name='baseline', write='commanded')
ARM.update(json.loads(os.environ.get('REAIM_LYRA_ARM', '{}')))
assert ARM['write'] == 'commanded', 'Lyra memory must keep its native commanded labels'
EVENTS = []


def _event(**kw):
    EVENTS.append(kw)
    log.info('[reaim] ' + json.dumps(kw, default=float)[:400], rank0_only=True)


def _inv(m):
    return torch.linalg.inv(m.double()).to(m.dtype)


# ---------------------------------------------------------------- camera feedback
P = ARI.Lyra2InferencePipeline
_orig_step = P.autoregressive_step
_orig_update = P._update_depth_cache


def reaim_step(self, *, cam_w2c_chunk, intrinsics_chunk, **kw):
    from pathlib import Path
    import hashlib
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from common import PoseWorker,rejoin
    from PIL import Image
    meta=json.load(open(os.environ['LONG_LYRA_META']))
    cam=cam_w2c_chunk
    # Native history starts with repeated anchor padding; it is not generated time.
    history=self.history_frames[:, :, self.start_index:]
    lo=int(history.shape[2])-1
    assert lo == int(self.cam_w2c.shape[1])-1, 'Generated history/camera timeline mismatch'
    if lo>0 and ARM['name']!='native':
        from video_conversion import history_rgb
        frames=history_rgb(history[0],formula='endpoint')
        h,w=frames.shape[1:3];mw=504;mh=round(h*mw/w)
        small=np.stack([np.asarray(Image.fromarray(f).resize((mw,mh),Image.Resampling.BICUBIC)) for f in frames])
        with np.load(meta['trajectory']) as z:
            plan=np.linalg.inv(z['w2c'].astype(np.float64));K=z['intrinsics'][0].astype(np.float64);depth=z['anchor_depth'].astype(np.float32)
        plan[:,:3,3]*=meta['pose_scale'];depth*=meta['pose_scale']
        K[0]*=mw/864;K[1]*=mh/480
        depth=np.asarray(Image.fromarray(depth).resize((mw,mh),Image.Resampling.BILINEAR))
        # Never change native history labels; external measurement is a read-only observer.
        da3dev=next(self.local_da3_model.parameters()).device
        worker=None
        try:
            self.local_da3_model.to('cpu');ARI._offload_diffusion_to_cpu(self.model,True);torch.cuda.empty_cache()
            with torch.random.fork_rng(devices=[0]):
                try:
                    worker=PoseWorker(Path(meta['out'])/'observer')
                    measured,info=worker.measure(small,K,depth)
                finally:
                    if worker is not None:worker.close()
        finally:
            self.local_da3_model.to(da3dev);ARI._restore_diffusion_to_gpu(self.model,True)
        n=int(cam.shape[-3]);future=plan[lo+1:lo+n+1];assert len(future)==n
        if ARM['name'] in ('correction','correction_gain'):
            previous=np.linalg.inv(self.cam_w2c[0,-1].detach().cpu().double().numpy())
            desired=rejoin(measured,plan[lo],future)
            commands=(previous@np.linalg.inv(measured))@desired
            if ARM['name']=='correction_gain':
                # Motion gain compensation (gain.ProjectedGainFloor), started at the first commanded pose.
                from gain import ProjectedGainFloor
                if not hasattr(self,'_reaim_gain'):
                    start=np.linalg.inv(self.cam_w2c[0,0].detach().cpu().double().numpy())
                    self._reaim_gain=ProjectedGainFloor(start,start)
                gi=self._reaim_gain.update(previous,measured)
                commands=self._reaim_gain.apply(commands,previous)
                _event(kind='gain',frame=lo,**gi)
            upd=torch.as_tensor(np.linalg.inv(commands),dtype=cam.dtype,device=cam.device)
            cam=upd[None] if cam.dim()==4 else upd
        elif ARM['name']=='sham':
            assert np.array_equal(rejoin(plan[lo],plan[lo],future),future)
            assert torch.equal(cam,cam_w2c_chunk)
        _event(kind='external_feedback',frame=lo,applied=ARM['name'] in ('correction','correction_gain'),measured=measured.tolist(),measurement=info,prefix_sha256=hashlib.sha256(frames.tobytes()).hexdigest())
        del frames,small
    result=_orig_step(self,cam_w2c_chunk=cam,intrinsics_chunk=intrinsics_chunk,**kw)
    return result

def reaim_update(self, end_px_idx):
    """Native depth-cache update; logs how far Lyra's own pose estimate is from the commands."""
    before = self.cam_w2c.clone()
    _orig_update(self, end_px_idx)
    new = [f for f in range(1, min(before.shape[1], self.cam_w2c.shape[1])) if f >= end_px_idx - int(self.model.framepack_num_new_video_frames)]
    res = [float((_inv(before[0, f])[:3, 3] - _inv(self.cam_w2c[0, f].to(torch.float32))[:3, 3]).norm()) for f in new[::8]]
    _event(kind='measured_minus_commanded', ar_idx=int(self.ar_idx), position_residual_every8=[round(r, 4) for r in res])


# ---------------------------------------------------------------- host-RAM: cached UMT5 prompt embedding
from lyra_2._src.inference import get_t5_emb as T5
_T5_CACHE = os.environ.get('REAIM_T5_CACHE', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prompt_umt5.pt'))


def reaim_umt5(prompts, device='cuda', max_length=512):
    cache = torch.load(_T5_CACHE, map_location='cpu', weights_only=False)
    texts = [prompts] if isinstance(prompts, str) else list(prompts)
    if 'prompts' in cache:                                  # multi-caption cache (lyra_captions.py)
        miss = [t for t in texts if t not in cache['prompts']]
        if miss:
            raise ValueError(f'caption not in UMT5 cache {_T5_CACHE}: {miss[0][:80]!r}')
        return torch.stack([cache['prompts'][t][:max_length] for t in texts]).to(device)
    if any(t != cache['prompt'] for t in texts):
        raise ValueError('cached UMT5 embedding exists only for the fixed default prompt')
    emb = cache['embedding'][:max_length].to(device)
    return emb.unsqueeze(0).repeat(len(texts), 1, 1)


if os.path.exists(_T5_CACHE):
    T5.get_umt5_embedding = reaim_umt5
    T5.get_umt5_embedding_offloaded = reaim_umt5

P.autoregressive_step = reaim_step
P._update_depth_cache = reaim_update

if __name__ == '__main__':
    argv = sys.argv[1:]
    out = argv[argv.index('--output_path') + 1]
    os.makedirs(out, exist_ok=True)
    json.dump(dict(ARM, argv=argv), open(os.path.join(out, 'reaim_arm.json'), 'w'), indent=1)
    sys.argv = ['lyra2_custom_traj_inference'] + argv
    if os.environ.get('REAIM_LYRA_BF16') == '1':                     # under --sequential_cpu_offload the net stays fp32 in host RAM
        import torch, gc                                          # (~61 GB with the DMD LoRA -> host OOM on 62 GB); cast it to the
        import lyra_2._src.utils.model_loader as _ml              # model's own dtype right after loading, as the official non-offload
        _orig_load = _ml.load_model_from_checkpoint               # path does (lyra2_custom_traj_inference.py:308-312)
        def _load_cast(*a, **k):
            model, config = _orig_load(*a, **k)
            model.net = model.net.to(dtype=model.tensor_kwargs['dtype']); gc.collect()
            print(f"[reaim] cast model.net to {model.tensor_kwargs['dtype']} on CPU (REAIM_LYRA_BF16=1)", flush=True)
            return model, config
        _ml.load_model_from_checkpoint = _load_cast
    try:
        # Hook the final native anchor depth, after MoGe alignment, before either
        # camera tensors or the initial reconstruction enter the pipeline.
        import importlib.util
        from pathlib import Path
        from anchor_scale import calibrate_lyra
        module = 'lyra_2._src.inference.lyra2_custom_traj_inference'
        source_path = importlib.util.find_spec(module).origin
        source = Path(source_path).read_text()
        marker = '        img_bchw = image_chw01.to(device=desired_device) * 2.0 - 1.0'
        assert source.count(marker) == 1, 'Native anchor hook moved; audit required'
        source = source.replace(marker, '        w2cs_T_44 = _calibrate_anchor(w2cs_T_44, depth_hw, mask_hw)\n' + marker)
        Path(out, 'native_scale_hook_source.py').write_text(source)
        exec(compile(source, source_path, 'exec'), dict(__name__='__main__', __file__=source_path,
             __package__='lyra_2._src.inference', _calibrate_anchor=calibrate_lyra))
    finally:
        with open(os.path.join(out, 'reaim_events.jsonl'), 'a') as fh:
            for e in EVENTS:
                fh.write(json.dumps(e, default=float) + '\n')
