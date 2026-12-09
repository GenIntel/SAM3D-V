# SAM 4D

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](http://arxiv.org/abs/2612.12129)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://genintel.github.io/SAM4D)
[![Code](https://img.shields.io/badge/Code-GitHub-black)](https://github.com/GenIntel/SAM4D)

Official implementation of "SAM 4D: Temporally Coherent Online Object Reconstruction"

Artur Jesslen, Berke Ceylan, León Begiristain, Adam Kortylewski

![A camera circles a teddy bear that hides a red gift box behind its back. SAM 3D drops the box once it is out of view, SAM 4D keeps it.](project_page/videos/bear.jpg)

*Input, SAM 3D and SAM 4D, both reconstructions seen from behind.*

**Keep what the video has seen. Generate only what it has not.**

SAM 4D turns the single-image generator SAM 3D into an online video model, with no fine-tuning and
no input beyond what SAM 3D already takes. Videos and results are on the
[project page](https://genintel.github.io/SAM4D).

🚧 **Code coming soon.**

The code for this project is not yet available. Stay tuned, it will be released here shortly.

## Citation

```bibtex
@article{jesslen2026sam4d,
  title   = {SAM 4D: Temporally Coherent Online Object Reconstruction},
  author  = {Jesslen, Artur and Ceylan, Berke and Begiristain, Le{\'o}n and Kortylewski, Adam},
  journal = {arXiv preprint arXiv:2612.12129},
  year    = {2026}
}
```
