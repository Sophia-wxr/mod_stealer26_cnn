# CNN/DNN model stealing attacks (CNN variant)

## Installation

1. You **need** to recompile the backend **first**:

From the root of the project:
```
cd mstealer/backend/booster/lib/source/ && make clean && make
cd .. && make
cd .. && make
```

2. Install all the required python extension using pip/pyenv.

The dependencies are found within `requirements.txt`.

## Project architecture (CNN variant)

This is an experimental codeset derived from the original `mod_stealer26` DNN attack framework, adapted for CNN (convolutional neural network) architectures.
The core idea of the attacks (piecewise-linear regions, signature recovery for layers, etc.) still applies because common CNNs with ReLU and linear layers are also piecewise-linear models.
However, convolution layers introduce weight sharing and spatial structure, so additional mapping code is required to convert between:

* convolution kernels / feature maps and an equivalent dense representation expected by the current attack backend, or
* a CNN-specific abstraction that exposes each convolution as a structured linear operator to the siever and attack modules.

This variant is meant as a starting point for such adaptations and is expected to evolve.
Currently the root contains:

* `model_stealer.py` (the main script)

### The `mstealer` directory

There are 2 libraries shared by the attack scripts:

* `libDNNLp.py` which is the `float64/low precision` (LP) backend based on `keras/tensorflow`.
* `libDNNHp.py` which is the multiprecision (HP) backend based on `mpmath`.

As well as a number of files to keep the `model_stealer.py` code cleaner:

* `display.py` related to display primitives
* `linearzone.py` containing the code managing fully linear zones
* `nlzone.py` containing the code managing non-linear zones, obviously only those that interest us - i.e., those close to hyperplanes
* `config.py` containing the configuration class (handling the solver configuration) which is written as a singleton design pattern.

Note: Each zone contains one or more points.

In `mstealer` we provide some attack implementations:

* `attack_layer0.py`: recovering signatures of the 1st layer (aka the input layer)
* `attack_layer1.py`: recovering signatures of the 2nd layer specifically (currently deprecated)
* `attack_layerN.py`: recovering signatures of the 2nd (or more) layer
* `attack_a0.py`: recovering of `a0` (currently only for the first layer)
* `attack_bij.py`: recovery of biases (currently only for the first layer)

The file `siever.py` contains the implementation of the siever handling the discovery of points of interest (linear or non-linear zones).

The rest of the attack code is in `model_stealer.py` at the root of the project.

### The `backend` directory

It contains a C backend usable in `LP` only. It is absolutely necessary to perform computations on models like `Eurocrypt` in reasonable time (see `models/models.md`).

### The `scripts` directory

Demonstrations of attacks are provided in the `scripts/` directory such as 

* `tests_batch_attack_layer0_instance_22_hp.sh`(useful for `SVD`)
* `tests_batch_attack_layer0_instance_recent_tests_lp.sh`
* `tests_batch_attack_layer0_instances_22_23_24_31_lp.sh`
* `tests_batch_attack_layer0_instances_25_26_lp.sh`
* `tests_batch_attack_layerN_instance_24_lp.sh` (attacks against the 2nd & above layer)
* `tests_dnn_accuracy.sh`

Additionally we provide `compile_backend.sh` to run from the root to compile the backend.

### The `models` directory

It contains a packed version of some of the DNN presented in various crypto conferences.
See `models/models.md` for more information.
