# Method

The world model generates the video in chunks and receives one camera pose (command) per frame of the next chunk. At every chunk boundary `t`, Re-Aim measures where the camera actually is and replaces the planned commands of the next chunk by corrected ones. All poses are camera-to-world transforms relative to the first camera, with positions in scene units (one unit = median depth of the first frame). The [controller](../src/camera_loop/controller.py) implements the rule below.

## Measure the camera

A geometry model (DA3) receives the first frame, up to 16 evenly spaced earlier generated frames and the latest frame, together with the intrinsics. It never sees the plan or the commands. The translation scale is the median ratio between the fixed depth of the first frame and the depth DA3 assigns to it. The estimate is accepted only if enough pixels have valid depth (at least 256 pixels and 20% of the first frame), the depth ratio is close to a single scale (90th over 10th percentile at most 4), and every pose is a valid rigid transform. Otherwise the rollout stops. Each adapter converts the measured pose `M` to its native camera convention; see [camera units](online_units.md).

## Re-aiming

**Target path.** For frame `t+i` of the next chunk (`i = 1..n`), the target pose is the planned pose shifted by a fraction of the current deviation that fades over the chunk: the position error `e = m - p_t` is added with weight `1 - i/n`, and the rotation error is removed by spherical interpolation from the error to the identity. The target path starts at the measured pose and reaches the plan at the last frame of the chunk, so there is no correction horizon to tune.

**Commands relative to the last command.** The model executes each new command relative to its last command `C`, not relative to the measured camera. Re-Aim therefore computes the motion from the measured pose to the target, `Δ_i = inverse(M) @ T_i`, and applies it to the last command: `C_{t+i} = C @ S(Δ_i)`. Earlier commands and the poses the model stores for them stay unchanged. The first chunk uses the plan. If a model stores its history under measured poses instead, the target path is sent directly.

## Motion gain compensation

Many models move farther than commanded, so each correction overshoots and the camera oscillates around the plan. Re-Aim divides each correction by the estimated motion gain, the ratio between executed and commanded motion.

For every generated chunk `k`, let `l_k` be the commanded camera displacement and `a_k` the measured displacement projected onto the commanded direction, both in the camera frame at the start of the chunk. The translation gain is

```
g_t = max(1, sum_k a_k / (sum_k l_k + 1e-8))
```

with the sums accumulated since the start of the video. The rotation gain `h_t` is obtained in the same way from the commanded and measured rotations. Both gains start at one and keep their previous value while the projected sum is not positive. `S` divides the translation of `Δ_i` by `g_t` and its rotation angle by `h_t`, keeping the rotation axis. With `g_t = h_t = 1` this is Re-Aim w/o gain compensation.

Projecting onto the commanded direction lets sideways jitter cancel; accumulating since the start stabilizes the estimate; rectifying at one leaves a model that moves less than commanded unchanged, so the commands are never enlarged. The same rule ([`ProjectedGainFloor`](../src/camera_loop/gain.py)) is used by every GPU adapter and by the [CPU example](../examples/reaim.py).
