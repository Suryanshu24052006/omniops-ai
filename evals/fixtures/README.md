# Eval image fixtures

Copy one image per class from the **held-out test split** (`data/models/test_split.json`, written by
`dl_model.train`) and convert it to PNG with these names:

| File | Source |
|---|---|
| `scratches_01.png` | NEU-DET test split, class `scratches` |
| `inclusion_01.png` | NEU-DET test split, class `inclusion` |
| `patches_01.png` | NEU-DET test split, class `patches` |
| `rolled_in_scale_01.png` | NEU-DET test split, class `rolled-in_scale` |
| `pitted_surface_01.png` | NEU-DET test split, class `pitted_surface` |
| `ood_not_steel.png` | any non-steel photo (out-of-distribution check) |

Never use training images here; that would inflate the classification numbers.
