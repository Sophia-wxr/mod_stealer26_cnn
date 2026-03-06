# List of models referenced within crypto publications

All of them are ReLU based DNN and fully connected.

Public dataset:

* MNIST:  digit recognition task, https://nextjournal.com/gkoehler/digit-recognition-with-keras
* CIFAR10: 10 different classes for recognition tasks

## Cryptanalytic Extraction of Neural Network Models - Carlini - CRYPTO 2020

* 784-128-1: 100,480 parameters (128*784 + 128)                [ model: MNIST ]
* 40-20-10-10-1: 1,110 parameters = 40*20 + 10*20 +10*10 + 10  [ model: artificiel ? ]
* 80-40-20-1: 4,020 parameters = 40*80 + 20*40 + 20*1          [ model: artificiel ? ]

## Polynomial Time Cryptanalytic Extraction of Neural Network Models - Shamir - Eurocrypt 2024

* 784-128-1      [ model: MNIST ]
* 100-200(3)-10  [ model: artificiel ? ]
* 3072-256(8)-10 [ model: CIFAR10 ]

CIFAR10 dataset, which has 3072 inputs, 8 hidden layers with 256 neurons each.
About 1.2 million neuronal parameters.

```
The CIFAR10 Dataset CIFAR10 is one of the typical benchmarking datasets
in visual deep learning. It contains a balanced ten-class subset of the 80 Million
Tiny Images [17]. Each of the ten classes (e.g., airplane, cat, and frog) contains
32 × 32 pixel RGB images, totaling 50,000 training and 10,000 test images.
```

```
Typical test accuracies for densely connected neural networks with pure ReLU
activation functions are around ≈ 0.53 [10].
We note that better test accuracies
are achieved using more advanced neural network architectures–beyond densely
connected layers with pure ReLU activation functions. The current state of the
art, Google Research’s so-called vision transformer (ViT-H/14), achieves 0.995
test accuracy on CIFAR10 [6, Table 2].
```

github: https://github.com/Crypto-TII/deti


## Hard-Label Cryptanalytic Extraction of Neural Network Models - Wang - ASIACRYPT 2024

Untrained:

* 25120-4-1: 100484 parameters: 4*25120 + 4*1   [ model: artificiel ? ]
* 50240-2-1: 100482 parameters: 50240*2 + 2*1   [ model: artificiel ? ]

Trained:

* 3072-2-1 [ model: cifar10 ]
* 784-2-1  [ model: mnist ]

github: https://github.com/AI-Lab-Y/NN_cryptanalytic_extraction

Evaluation du réseau:
https://github.com/AI-Lab-Y/NN_cryptanalytic_extraction/blob/main/eval_victim_nets.py

```Python
$ python eval_victim_nets.py 
loading cifar10 dataset...

showing an example image for cifar10 dataset...

testing accuracy...
Accuracy of cifar10-0vs1 model is 0.812.
Accuracy of cifar10-2vs3 model is 0.689.
Accuracy of cifar10-4vs5 model is 0.687.
Accuracy of cifar10-6vs7 model is 0.8405.
Accuracy of cifar10-8vs9 model is 0.7995.
```

```Python
$ python eval_victim_nets.py
loading mnist dataset...

showing an example image for mnist dataset...

testing accuracy...
Accuracy of mnist-0vs1 model is 0.9035460992907801.
Accuracy of mnist-2vs3 model is 0.8496571988246817.
Accuracy of mnist-4vs5 model is 0.8569903948772679.
Accuracy of mnist-6vs7 model is 0.9290030211480362.
Accuracy of mnist-8vs9 model is 0.9500756429652042.
```

## Polynomial Time Cryptanalytic Extraction of Deep Neural Networks in the Hard-Label Setting - Eurocrypt 2025

* 3072-256×8-10: 1.25M parameters                                                             [ model: CIFAR10 ]
* 3072-256×3-64-10: 0.9M parameters (934528 parameters = 3072*256 + 256*256*2 + 64*256+10*64) [ model: CIFAR10 ]

github: (none)


## CNN models for mod_stealer26_cnn (for attack migration)

All CNNs below:

* use ReLU as the only non-linearity (plus optional softmax at the last layer),
* have moderate parameter counts, so that single-model attacks are expected to finish within ≲ 1 hour on a reasonable GPU/CPU setup (assuming implementations comparable to existing DNN attacks),
* are designed as candidates for adapting the DNN model-stealing attacks to CNN architectures.

The concrete Keras definitions of these CNNs are provided in `cnn_models.py`.

### 1. mnist_cnn_small

* Dataset: MNIST (28×28, 1-channel grayscale, 10 classes)
* Architecture:
  * Conv2D(16, 3×3, padding="same", strides=2) + ReLU
  * Flatten
  * Dense(64) + ReLU
  * Dense(10)
* Rough parameter count: ≈ 30k
* Intended use: very small CNN for fast end-to-end attack prototyping.

### 2. mnist_cnn_medium

* Dataset: MNIST
* Architecture:
  * Conv2D(32, 3×3, padding="same") + ReLU
  * Conv2D(32, 3×3, padding="same", strides=2) + ReLU
  * Conv2D(64, 3×3, padding="same") + ReLU
  * Conv2D(64, 3×3, padding="same", strides=2) + ReLU
  * Flatten
  * Dense(128) + ReLU
  * Dense(10)
* Rough parameter count: ≈ 200k
* Intended use: medium-size CNN on MNIST, closer to typical practical models while still attackable within reasonable time.

### 3. cifar10_cnn_small

* Dataset: CIFAR10 (32×32, 3-channel RGB, 10 classes)
* Architecture:
  * Conv2D(32, 3×3, padding="same", strides=2) + ReLU
  * Conv2D(64, 3×3, padding="same", strides=2) + ReLU
  * Flatten
  * Dense(128) + ReLU
  * Dense(10)
* Rough parameter count: ≈ 300k
* Intended use: entry-level CNN on CIFAR10 for migrating attacks to colored images and slightly deeper conv stacks.

### 4. cifar10_cnn_medium

* Dataset: CIFAR10
* Architecture:
  * Conv2D(32, 3×3, padding="same") + ReLU
  * Conv2D(32, 3×3, padding="same", strides=2) + ReLU
  * Conv2D(64, 3×3, padding="same") + ReLU
  * Conv2D(64, 3×3, padding="same", strides=2) + ReLU
  * Flatten
  * Dense(256) + ReLU
  * Dense(10)
* Rough parameter count: ≈ 700k
* Intended use: VGG-style CNN for CIFAR10 with moderate depth; still attackable within practical time bounds.

### 5. cifar10_resnet20_tiny

* Dataset: CIFAR10
* Architecture: a ResNet-20–style small residual CNN with:
  * Initial Conv2D(16, 3×3, padding="same") + ReLU
  * 3 residual stages with 3 basic blocks each (16, 32, 64 filters), each block:
    * Conv2D(filters, 3×3, padding="same") + ReLU
    * Conv2D(filters, 3×3, padding="same")
    * (optional 1×1 conv in the shortcut when downsampling)
    * skip connection added to the block output, followed by ReLU
  * GlobalAveragePooling2D
  * Dense(10)
* Rough parameter count: ≈ 270k–300k (depending on exact downsampling scheme)
* Intended use: testing attack adaptation to residual CNNs while keeping the network small enough for ≲ 1-hour attacks in typical experimental settings.
