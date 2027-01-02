# Experiment 81, step 3: settings of the two remedies

Written on 1 January 2027, after the practice run of the unchanged method and before any run of a remedy. The remedies, the limits and "at most three practice runs" are from the plan of 31 December 2026
(`2026-12-31-exp81-instruments.md`); only their settings are new.

## Why they are needed

Practice pairs solved below 2 mm by the unchanged method, one T4, 54 tasks without an error:

| Version | Pelvis (limit 23 of 24) | Femur (limit 26 of 28) | Median error of the network's prediction, pelvis and femur |
|---|---|---|---|
| no instruments | 23 | 28 | 15 and 16 mm |
| two wires | 18 | 15 | 83 and 39 mm |
| all tools | 2 | 3 | 217 and 44 mm |

Both steps suffer. The predictions get much worse, and with all tools the search also fails from starts that it normally corrects: 3 of 12 from less than 40 mm.

## Leave metal out (`pair-mask`)

- Metal is every pixel of the X-ray that is darker than its surroundings by more than 1.0 in the natural logarithm of the brightness. Surroundings: the image without dark things narrower than 60 mm on the detector
  (a grey closing with a square). The mask is widened by 2 mm.
- These numbers were chosen on eight X-rays of the two practice patients. There every pixel that lost more than 30% of its light is marked. Without drawn instruments 0 to 0.5% of the pelvic X-rays is marked and about
  6% of the femoral ones, mostly real pins and the dark frame of the image.
- The mask acts on all three comparisons of the search: the shifts by correlation, the screening and the refinement. Gradients that touch a marked pixel count in neither image. The network's input is not changed.
- Every search records the share left out and how often each X-ray was compared; a search of which one comparison bypassed the mask is refused.

## Teach the network (`pair-taught`)

- Three quarters of the training images get one to eight random instruments: cylinders (radius 0.6 to 12 mm, length 40 to 200 mm) and, one in five, plates (10 to 50 mm wide, 1 to 5 mm thick), of steel (70%) or titanium,
  in random directions around the patient's depth. They are not the drawings of the pairs, whose instruments lie inside these ranges.
- Same light model as the drawings (5% scatter). The image is darkened as XVR would prepare an acquired X-ray, so bone looks fainter beside metal.
- Seed, poses, augmentation and the 2000 updates are those of the plain network; the instruments have their own random numbers.

## Order and rule

One job on the practice pairs: both networks of both patients, then both remedies together (`pair-both`) on all 52 pairs, then the single ones pair by pair. A single remedy ends as soon as one of its limits is out of reach.

A remedy is taken if it solves 23 of 24 and 26 of 28 with wires and with all tools, and not fewer pairs without instruments than the unchanged method (23 and 28). The simplest one counts: leaving metal out, then teaching the
network, then both. If none is good enough there is no test, and the paper names instruments as a limit.

**Cost:** 1.6 h for each remedy searched in full, at most 5.5 h together.
