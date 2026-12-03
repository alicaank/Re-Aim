# Camera tracking on DL3DV

Mean position error (scene units, lower is better) over the 52 DL3DV scenes with 480 frames. The World model and Re-Aim columns are Table 1 of the paper; Re-Aim w/o gain compensation is the ablation of Sec. 4.4. Also on the [project page](https://alicaank.github.io/Re-Aim/#results).

| Model | World model | Re-Aim w/o gain compensation | Re-Aim |
| --- | ---: | ---: | ---: |
| Lyra-2 | 0.083 | 0.029 | 0.017 |
| SANA-WM | 1.032 | 0.142 | 0.056 |
| Matrix-Game 3.5 | 0.157 | 0.039 | 0.046 |
| WorldWarp | 0.263 | 0.202 | 0.190 |
| DreamX-World | 0.229 | 0.069 | 0.078 |
| HY-WorldPlay | 1.066 | 0.046 | 0.060 |

See [evaluation](evaluation.md) to score new runs.
