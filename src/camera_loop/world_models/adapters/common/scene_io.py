"""Shared helpers for the external-model adapters: batch access, depth remapping between pixel grids,
the command-free DA3 measurement, and the compact run format the scorers read.

Import-light on purpose (numpy + PIL at module level, torch only inside functions), because it is imported
from several model environments.

Batch layout (see docs/datasets.md):
  index.json                 scenes: name, image, caption, per-model prompts, metres per anchor unit, ...
  images/<name>.png          864x480 conditioning frame (lossless PNG)
  trajectories/<name>.npz    w2c [T,4,4] anchor-relative OpenCV, translation in anchor-median-depth units,
                             w2c_overrun (same path continued, used only for chunk overrun, never scored),
                             intrinsics [T,3,3] pixel K at 864x480, anchor_depth [480,864] (NaN = no data)
  captions/<name>.json       {"0": caption}

Run format, written by save_run():
  <out>/<arm>/<name>_s<seed>.mp4  frame 0 = the model's processed first frame, then the generated frames, at the model's
                                  native output resolution; H.264 crf 12, yuv420p, 16 fps. The mp4 is renamed into place
                                  last, so its existence marks a finished run.
  <out>/<arm>/<name>_s<seed>.json planned / commanded / measured poses per frame, K_out, out_hw, events and settings.
"""
import json, os, shutil, subprocess
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
BATCH = Path(os.environ.get('CAMERA_BATCH', str(HERE / 'batch')))   # set by the launchers
N_FRAMES = 160                                                                    # generated frames scored for every model
FFMPEG = '@WORKSPACE@/analysis/reaim/tools/bin/ffmpeg'   # ffmpeg binary (mapped through path_map)
MP4_ARGS = ['-c:v', 'libx264', '-preset', 'slow', '-crf', '12', '-pix_fmt', 'yuv420p']


def index():
    return json.load(open(BATCH / 'index.json'))


def index_scene(name):
    return [x for x in index()['scenes'] if x['name'] == name][0]


def free_gib(path='@HOME_ROOT@'):
    return shutil.disk_usage(path).free / 2 ** 30


def scene(name):
    """Everything a harness needs for one batch video (poses float64, c2w = inv(w2c))."""
    idx = index(); s = [x for x in idx['scenes'] if x['name'] == name][0]
    with np.load(BATCH / 'trajectories' / f'{name}.npz') as z:
        w2c = z['w2c'].astype(np.float64); ext = z['w2c_overrun'].astype(np.float64)
        K = z['intrinsics'][0].astype(np.float64); depth = z['anchor_depth'].astype(np.float32)
    c2w = np.linalg.inv(w2c); c2w_ext = np.linalg.inv(ext)
    c2w_ext[:len(c2w)] = c2w                                                       # identical by construction; scored frames use w2c
    return dict(s, w2c=w2c, c2w=c2w, c2w_ext=c2w_ext, K=K, depth=depth, image_path=str(BATCH / s['image']),
                anchor=np.asarray(Image.open(BATCH / s['image']).convert('RGB')))


def remap_depth(depth, K_src, K_dst, hw_dst):
    """Resample a per-pixel depth map of a pinhole view onto another pixel grid of the SAME camera (resize / crop / stretch:
    only K changes). Bilinear; NaN where the destination ray falls outside the source image or hits a NaN."""
    H, W = hw_dst; h, w = depth.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    us = (u - K_dst[0, 2]) / K_dst[0, 0] * K_src[0, 0] + K_src[0, 2]
    vs = (v - K_dst[1, 2]) / K_dst[1, 1] * K_src[1, 1] + K_src[1, 2]
    inside = (us >= 0) & (us <= w - 1) & (vs >= 0) & (vs <= h - 1)
    us = np.clip(us, 0, w - 1); vs = np.clip(vs, 0, h - 1)
    u0 = np.minimum(np.floor(us).astype(int), w - 2); v0 = np.minimum(np.floor(vs).astype(int), h - 2); a = us - u0; b = vs - v0
    d = depth.astype(np.float64); out = np.zeros((H, W)); bad = ~inside
    for dv, du, wt in ((0, 0, (1 - a) * (1 - b)), (0, 1, a * (1 - b)), (1, 0, (1 - a) * b), (1, 1, a * b)):
        x = d[v0 + dv, u0 + du]; use = wt > 0
        out += np.where(use, wt * np.nan_to_num(x), 0.); bad |= use & ~np.isfinite(x)           # zero-weight NaN neighbours do not count
    out[bad] = np.nan
    return out.astype(np.float32)


def scale_crop_K(K, sx, sy, left=0., top=0.):
    """Pixel K after resizing by (sx, sy) and cropping (left, top) pixels of the resized image."""
    K2 = np.asarray(K, np.float64).copy(); K2[0, 0] *= sx; K2[0, 2] = K2[0, 2] * sx - left; K2[1, 1] *= sy; K2[1, 2] = K2[1, 2] * sy - top
    return K2


def k_worldplay(K, src_wh, out_wh):
    """wan/inference/pipeline_wan_w_mem_relative_rope.py resize_center_crop_to_tensor: proportional LANCZOS resize to cover
    (int() truncation), centre crop. 864x480 -> 979x544 -> crop x 9..969."""
    (ow, oh), (tw, th) = src_wh, out_wh
    s = max(tw / ow, th / oh); nw, nh = int(ow * s), int(oh * s); left, top = (nw - tw) // 2, (nh - th) // 2
    return scale_crop_K(K, nw / ow, nh / oh, left, top), (nw, nh, left, top)


def se3_interp(delta, w):
    """Fraction w of a relative SE(3) motion: geodesic rotation and linear translation."""
    from scipy.spatial.transform import Rotation, Slerp
    rot = Rotation.from_matrix(delta[:3, :3])
    r = Slerp([0., 1.], Rotation.concatenate([Rotation.identity(), rot]))(w).as_matrix()
    out = np.eye(4); out[:3, :3] = r; out[:3, 3] = w * delta[:3, 3]
    return out


def _pad44(e):
    e = np.asarray(e, dtype=np.float64)
    if e.shape[-2] == 3:
        o = np.tile(np.eye(4), (e.shape[0], 1, 1)); o[:, :3, :4] = e; return o
    return e


def da3_window(da3, anchor, anchor_depth, frames, K, max_views=20, tail=16):
    """Command-free DA3 measurement (poses only); NaN anchor-depth pixels are excluded from the scale median:
    DA3 on [anchor + frames], per-frame c2w
    relative to the anchor view, ONE scale from DA3's anchor depth vs the stored gauge depth (median 1 = anchor-depth units)."""
    import torch
    with torch.no_grad():
        views = [anchor] + list(frames)
        if len(views) > max_views:
            tl = list(frames[-tail:]); ctx = list(frames[:-tail])
            nctx = max(0, max_views - 1 - len(tl))
            pick = np.linspace(0, len(ctx) - 1, nctx).round().astype(int) if ctx and nctx else []
            views = [anchor] + [ctx[i] for i in pick] + tl
            idx = [None] * (len(frames) - tail) + list(range(len(views) - tail, len(views)))
        else:
            idx = list(range(1, len(views)))
        Ks = np.repeat(np.asarray(K, dtype=np.float32)[None], len(views), 0)
        pred = da3.inference(image=views, intrinsics=Ks, extrinsics=None, align_to_input_extrinsics=False,
                             align_to_input_ext_scale=False, infer_gs=False, process_res=504, export_dir=None)
        w2c = _pad44(pred.extrinsics); rel = np.stack([w2c[0] @ np.linalg.inv(w2c[i]) for i in range(len(views))])
        d0 = np.asarray(pred.depth[0], dtype=np.float64)
        ours = torch.nn.functional.interpolate(torch.as_tensor(anchor_depth)[None, None].float(), size=d0.shape,     # NaN propagates ->
                                               mode='bilinear', align_corners=False)[0, 0].numpy()                     # excluded below
        ok = np.isfinite(d0) & (d0 > 0) & np.isfinite(ours) & (ours > 0); scale = float(np.median(ours[ok] / d0[ok]))
        rel[:, :3, 3] *= scale
        return dict(poses=[None if j is None else rel[j] for j in idx], scale=scale, valid_px=int(ok.sum()))


def _jdefault(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_mp4(path, frames, fps=16):
    """uint8 [T,H,W,3] (or list) -> H.264 crf 12 / preset slow / yuv420p mp4 through the static ffmpeg binary."""
    frames = [np.ascontiguousarray(f, dtype=np.uint8) for f in frames]; h, w = frames[0].shape[:2]
    assert h % 2 == 0 and w % 2 == 0, f'yuv420p needs even sizes, got {w}x{h}'
    p = subprocess.Popen([FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-',
                          *MP4_ARGS, '-threads', '4', '-movflags', '+faststart', '-f', 'mp4', str(path)], stdin=subprocess.PIPE)
    for f in frames:
        assert f.shape[:2] == (h, w)
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f'ffmpeg failed writing {path}')


def planned_c2w(name):
    """Per-frame planned path (the batch's recorded c2w)."""
    with np.load(BATCH / 'trajectories' / f'{name}.npz') as z:
        return np.linalg.inv(z['w2c'].astype(np.float64))


def per_frame_poses(log, name):
    """Adds planned_per_frame (0..160) and commanded / measured keyed by frame index (pose_frame_ids: 4j for latent models)."""
    out = dict(planned_per_frame=planned_c2w(name)[:N_FRAMES + 1].tolist())
    ids = log.get('pose_frame_ids')
    if ids is not None:
        for k in ('planned', 'commanded', 'measured'):
            if k in log:
                out[k + '_by_frame'] = {str(f): log[k][i] for i, f in enumerate(ids) if f <= N_FRAMES and i < len(log[k])}
    return out


def save_run(dst, frames, frame0, K, log, preprocess=None):
    """dst = <out>/<arm>/<name>_s<seed>.mp4; frames[f-1] = generated frame f (f = 1..>=160), uint8 HxWx3 native size;
    frame0 = the model's processed first frame (same size); K = pixel K of these frames."""
    dst = Path(dst).with_suffix('.mp4'); dst.parent.mkdir(parents=True, exist_ok=True)
    assert len(frames) >= N_FRAMES, f'{len(frames)} frames < {N_FRAMES}'
    seq = [np.asarray(frame0)] + [np.asarray(frames[f]) for f in range(N_FRAMES)]
    hw = list(seq[1].shape[:2]); assert list(seq[0].shape[:2]) == hw, f'frame 0 {seq[0].shape} vs generated {seq[1].shape}'
    tmp = dst.with_name(dst.stem + '.tmp.mp4'); write_mp4(tmp, seq)
    extra = per_frame_poses(log, log['scene']) if 'scene' in log else {}
    with open(dst.with_suffix('.json.tmp'), 'w') as f:
        json.dump(dict(log, **extra, K_out=np.asarray(K).tolist(), out_hw=hw, frames_in_mp4=len(seq), preprocess=preprocess or log.get('model'),
                       mp4=dict(codec='libx264', crf=12, preset='slow', pix_fmt='yuv420p', fps=16, frame0='processed input frame')), f, default=_jdefault)
    os.replace(dst.with_suffix('.json.tmp'), dst.with_suffix('.json'))
    os.replace(tmp, dst)                                                              # mp4 last: its existence marks a finished run
    return dst


def preprocess(model, img, out_wh=None):
    """Each model's OFFICIAL first-frame preprocessing applied to an 864x480 uint8 frame (used for frame 0 of Lyra runs and for
    the recording frames the DINO/LPIPS references are made from, so generated and reference frames share one geometry).
    Geometry = k_<model> above."""
    pil = Image.fromarray(np.asarray(img, np.uint8)); w, h = pil.size
    if model == 'worldplay':                                                         # resize_center_crop_to_tensor
        W, H = out_wh or (960, 544); _, (nw, nh, l, t) = k_worldplay(np.eye(3), (w, h), (W, H))
        return np.asarray(pil.resize((nw, nh), Image.LANCZOS).crop((l, t, l + W, t + H)))
    if model == 'lyra':                                                              # cv2.resize INTER_LINEAR stretch
        import cv2
        W, H = out_wh or (832, 480); return cv2.resize(np.asarray(img, np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
    if model == 'matrixgame':                                                        # MG3.5 unified_dataset._video_frames_uint8_to_normalized_tensor:
        import torch                                                                 # centre crop only if larger, then bilinear antialias stretch
        W, H = out_wh or (1280, 704); a = np.asarray(img, np.uint8); h0, w0 = a.shape[:2]
        ch, cw = min(h0, H), min(w0, W); t, l = max((h0 - ch) // 2, 0), max((w0 - cw) // 2, 0); a = a[t:t + ch, l:l + cw]
        x = torch.from_numpy(np.array(a)).permute(2, 0, 1)[None].float()
        x = torch.nn.functional.interpolate(x, size=(H, W), mode='bilinear', align_corners=False, antialias=True)
        return x[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()
    raise ValueError(model)
