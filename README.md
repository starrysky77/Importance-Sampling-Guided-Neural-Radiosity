Importance Sampling Guided Neural Radiosity
---

Code release for the paper, *Importance Sampling Guided Neural Radiosity*. The implementation is based primarily on Neural Radiosity.


## Environment Setup

Prepare an environment with CUDA 11.8， torch 2.6.0.

```
pip install -r init/requirements.txt
```

Newer versions of CUDA and PyTorch and Mitsuba should work but have not been tested.

### Installing OpenEXR

1. Linux users should install `libopenexr-dev`
1. Windows users should use Conda and run `conda install -c conda-forge openexr`

## How to Train

We provide a scene in `./data/gnr-data`

To train for providede scene, first run **in this folder**:

```bash
source ./init/init.source  # do this once per shell
```

then use following command for our method and original method
```
bash ./sample_scripts/all_scenes/veach_bidr.sh "rendering.integrator=combine_specular" "rendering.config.m=32" "rendering.spp=32" "n_steps=30000" "rendering.guiding_init.function=guiding_net"

```

```
bash ./sample_scripts/all_scenes/veach_bidr.sh "rendering.integrator=nerad_specular"

```

the result will be placed in `.output/nerad/`
