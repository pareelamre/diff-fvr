# exp70: training images from another renderer

Reading fixed in the plan (`docs/plans/2026-12-25-exp70-training-image-renderers.md`): **case 2, NanoDRR does as well, so nothing here is specific to the Fourier renderer**. One training seed, three patients.

XVR's renderer in the same session: 0.429 s per update.

| Training images | Update with setup share (s) | Speedup | Success | With Fourier search | Faster | Usable |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| XVR (exp68) | 0.438 | | 11/30 | 13/30 | | |
| fourier | 0.129 | 3.3x | 13/30 | 13/30 | yes | yes |
| nanodrr | 0.135 | 3.2x | 13/30 | 12/30 | yes | yes |

| Patient | Images | Success | Median start (mm) | Held-out (mm) | Render (s) | Setup (s) | Training (s) | Image NCC | Gradient NCC | Updates with other kept images |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| femur/subject04 | XVR | 0/9 | 131.2 | 9.1 | 0.356 | 15 | 927 |  |  | 0 of 2000 |
| femur/subject04 | fourier | 0/9 | 117.2 | 14.2 | 0.054 | 18 | 307 | 0.967 | 0.547 | 1 of 2000 |
| femur/subject04 | nanodrr | 0/9 | 135.7 | 7.6 | 0.061 | 15 | 331 | 0.999 | 0.992 | 0 of 2000 |
| femur/subject02 | XVR | 3/11 | 41.6 | 8.9 | 0.358 | 17 | 935 |  |  | 0 of 2000 |
| femur/subject02 | fourier | 5/11 | 35.5 | 11.1 | 0.054 | 17 | 308 | 0.968 | 0.655 | 0 of 2000 |
| femur/subject02 | nanodrr | 5/11 | 28.5 | 11.2 | 0.054 | 15 | 315 | 0.999 | 0.991 | 0 of 2000 |
| deepfluoro/subject04 | XVR | 8/10 | 31.6 | 12.1 | 0.356 | 16 | 928 |  |  | 0 of 2000 |
| deepfluoro/subject04 | fourier | 8/10 | 24.1 | 20.5 | 0.057 | 17 | 319 | 0.992 | 0.752 | 1 of 2000 |
| deepfluoro/subject04 | nanodrr | 8/10 | 33.2 | 12.8 | 0.032 | 16 | 280 | 1.000 | 0.998 | 0 of 2000 |
