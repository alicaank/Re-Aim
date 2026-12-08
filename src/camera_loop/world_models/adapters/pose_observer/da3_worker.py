"""Estimate camera poses from generated frames with DA3 in a separate interpreter.

Protocol (one JSON object per line): worker prints  READY {...}  once DA3 is loaded (on CPU); then for each stdin line
  {"cmd": "measure", "req": <npz>, "out": <npz>}  -> reply {"ok": true, ...} after writing <out> (poses (Q,4,4), NaN = none)
  {"cmd": "quit"}                                -> exits
req npz: anchor (H,W,3) u8, frames (N,H,W,3) u8 with frames[i] = video frame i+1, K (3,3) pixel K of these images,
         query (Q,) video frame indices >= 1, anchor_depth (h,w) f32 or size-0 (= keep DA3's own units), max_views, tail.
DA3 is moved to the GPU for each request and back to the CPU afterwards, so it holds no GPU
memory during generator inference.

REAIM_OBSERVER_QUALITY=report|enforce (set by the Lyra, SANA and WorldWarp runners) adds geometry diagnostics
(quality.py: anchor-depth agreement and valid SE(3) poses) to every reply; 'enforce' rejects a measurement that fails
them. Unset, the observer returns the plain DA3 estimate.
"""
import json, os, sys, time, traceback
import numpy as np
import torch

MP = '@WORKSPACE@/analysis/reaim/pose_observer'
if MP not in sys.path:
    sys.path.insert(0, MP)
from realized_pose import load_da3, realized_poses as native_realized_poses   # noqa: E402
from quality import GeometryQualityError, depth_quality, pose_quality          # noqa: E402

QUALITY = os.environ.get('REAIM_OBSERVER_QUALITY')
if QUALITY not in (None, 'report', 'enforce'):
    raise ValueError('REAIM_OBSERVER_QUALITY must be report or enforce')


def realized_poses(da3, anchor_rgb, anchor_depth, frames, K, max_views=16, tail=4):
    """DA3 estimate; with REAIM_OBSERVER_QUALITY set, the native poses and scale plus quality diagnostics."""
    if QUALITY is None:
        return native_realized_poses(da3, anchor_rgb, anchor_depth, frames, K, max_views=max_views, tail=tail)
    diagnostics = {}

    class Checked:                      # checks DA3's anchor depth against the fixed anchor depth
        def inference(self, *args, **kwargs):
            pred = da3.inference(*args, **kwargs)
            d = np.asarray(pred.depth[0], dtype=np.float64)
            if anchor_depth is None:
                q = dict(passed=False, reasons=['missing_fixed_anchor_depth'])
            else:
                reference = torch.nn.functional.interpolate(torch.as_tensor(anchor_depth)[None, None].float(), size=d.shape,
                                                            mode='bilinear', align_corners=False)[0, 0].numpy()
                q = depth_quality(reference, d)
            diagnostics['depth'] = q
            if not q['passed'] and QUALITY == 'enforce':
                raise GeometryQualityError(q)
            return pred

    poses, info = native_realized_poses(Checked(), anchor_rgb, anchor_depth, frames, K, max_views=max_views, tail=tail)
    diagnostics['pose'] = pose_quality(poses); diagnostics['mode'] = QUALITY
    diagnostics['passed'] = diagnostics['depth']['passed'] and diagnostics['pose']['passed']
    if QUALITY == 'enforce' and not diagnostics['pose']['passed']:
        raise GeometryQualityError(diagnostics['pose'])
    info['quality'] = diagnostics
    return poses, info


def measure(da3, anchor, frames, K, query, anchor_depth, max_views, tail):
    """Returns (poses (Q,4,4) NaN where DA3 gave none, per-call info list)."""
    query = [int(q) for q in query]
    out = np.full((len(query), 4, 4), np.nan); calls = []
    for c0 in range(0, len(query), tail):
        chunk = query[c0:c0 + tail]
        ctx = [frames[i - 1] for i in range(1, chunk[0])]                     # every earlier generated frame
        views = ctx + [frames[q - 1] for q in chunk]
        t0 = time.time()
        poses, info = realized_poses(da3, anchor, anchor_depth, views, K, max_views=max_views, tail=len(chunk))
        for k, q in enumerate(chunk):
            p = poses[len(ctx) + k]
            if p is not None and np.isfinite(p).all():
                out[c0 + k] = p
        calls.append(dict(frames=[chunk[0], chunk[-1]], n=len(chunk), scale=float(info['scale']), views=int(info['views']),
                          sec=round(time.time() - t0, 2), quality=info.get('quality')))
    return out, calls


class _FakeDA3:
    """REAIM_DA3_FAKE=1 (protocol test only, no weights): identity cameras, unit depth."""
    def to(self, *a, **k):
        return self

    def inference(self, image, **kw):
        class P:
            pass
        p = P(); n = len(image); h, w = np.asarray(image[0]).shape[:2]
        p.extrinsics = np.tile(np.eye(4)[:3], (n, 1, 1)); p.depth = np.ones((n, h, w), np.float32); return p


def main():
    proto = os.fdopen(os.dup(1), 'w', buffering=1)                            # protocol channel
    os.dup2(2, 1)                                                               # any library print -> stderr
    sys.stdout = sys.stderr
    fake = os.environ.get('REAIM_DA3_FAKE') == '1'
    dev = 'cuda' if torch.cuda.is_available() and not fake else 'cpu'
    t0 = time.time(); da3 = _FakeDA3() if fake else load_da3('cpu')
    proto.write('READY ' + json.dumps(dict(load_sec=round(time.time() - t0, 1), device=dev, pid=os.getpid(), fake=fake)) + '\n')
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get('cmd') == 'quit':
                break
            z = np.load(req['req'])
            ad = z['anchor_depth']; ad = ad if ad.size else None
            t1 = time.time()
            if dev == 'cuda':
                torch.cuda.reset_peak_memory_stats(); da3.to('cuda')
            try:
                poses, calls = measure(da3, z['anchor'], z['frames'], z['K'], z['query'], ad, int(z['max_views']), int(z['tail']))
            finally:
                if dev == 'cuda':
                    da3.to('cpu'); torch.cuda.empty_cache()
            tmp = req['out'] + '.tmp.npz'
            np.savez(tmp, poses=poses); os.replace(tmp, req['out'])
            proto.write(json.dumps(dict(ok=True, sec=round(time.time() - t1, 2), calls=calls, n_valid=int(np.isfinite(poses[:, 0, 0]).sum()),
                                        peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == 'cuda' else 0.)) + '\n')
        except Exception as e:                                                  # keep serving; the driver decides
            traceback.print_exc()
            proto.write(json.dumps(dict(ok=False, error=f'{type(e).__name__}: {e}', quality=getattr(e, 'quality', None))) + '\n')


if __name__ == '__main__':
    main()
