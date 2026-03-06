#!/usr/bin/env python3

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import sys
import pickle
import tensorflow as tf
from numpy import loadtxt
import numpy as np
tf.keras.backend.set_floatx('float64')
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

sys.path.append("./mstealer")
from libDNN import DnnAttack
sys.path.append("./backend/booster")
import booster
from mstealer.stats import Stats
stats = Stats()

###
# Float64 backend with tensorflow / keras
###

class DnnPointFloat64(np.ndarray):
    # https://numpy.org/doc/2.1/user/basics.subclassing.html

    def __new__(cls, input_array, dnnobj=None):
        # Input array is an already formed ndarray instance
        # We first cast to be our class type
        obj = np.asarray(input_array).view(cls)
        # add the new attribute to the created instance
        obj.dnnobj = dnnobj
        # Finally, we must return the newly created object:
        return obj

    def __array_finalize__(self, obj):
        # see InfoArray.__array_finalize__ for comments
        if obj is None: return
        self.dnnobj = getattr(obj, 'dnnobj', None)

    def __str__(self):
        return ','.join(map(lambda x: f"{x}", self))

    def norm(self):
        return np.linalg.norm(self)

    def matmult(self, M):
        return DnnPointFloat64(np.linalg.matmul(M, np.array(self)))

class DnnAttackFloat64(DnnAttack):

    def __init__(self, seed=42):
        self.set_seed(seed)
        super().__init__(seed)
        self.c_dnn = None
        self.is_HP = False
        # For generic backend (Dense / CNN tail)
        self.layers = []  # list of (W, b) for Dense tail or other linear layers

    ###
    # Display - limited precision to 15 digits
    ###

    def display_point(self, name, P, prefix=''):
        print(f"{prefix}{name} = {P}")

    def display_points(self, name, Ps, prefix=''):
        print(f"{prefix}{name}:")
        for P in Ps:
            print(f"\t{P}")

    def display_float(self, name, val, prefix=''):
        print(f"{prefix}{name} = {val:.15f}")

    def __format_vector(self, V):
        L = []
        for v in V:
            L.append(f'{v:.15f}')
        s0 = '[' + ', '.join(L) + ']'
        return s0

    def display_vector(self, name, V):
        s = f'{name} = {self.__format_vector(V)}'
        print(s)

    def display_matrix(self, name, M):
        L = []
        for m in M:
            L.append('  ' + self.__format_vector(m))
        s0  = ',\n'.join(L)
        s = f'{name} = [\n{s0}\n]'
        print(s)

    def display(self):
        '''
        Prints the parameter of a specific DNN.
        '''
        assert self.model
        # ~ self.model.summary()
        print("--------- DNN -------------")
        for i in range(self.get_nr_layers()):
            Mi, Bi = self.model.get_layer(index=i).get_weights()
            self.display_matrix('M%d' % i, Mi)
            self.display_vector('B%d'%i, Bi)
        print("---------------------------")

    ###
    # Helpers to construct equivalent Dense representations of CNNs
    ###

    def _conv2d_to_dense_matrix(self, conv_layer, input_shape):
        """
        Build the equivalent dense matrix W, b for a Conv2D layer acting on a
        single input tensor of shape `input_shape` (H, W, C).

        The mapping is:
            x_flat (H*W*C,) -> z_flat (H_out*W_out*C_out,) = W @ x_flat + b

        Notes:
        - This only supports standard Conv2D (no dilation) with padding in
          {"valid", "same"}.
        - For architectures in this project (small CNNs), the resulting
          matrices are large but still manageable for experiments.
        """
        if not isinstance(conv_layer, tf.keras.layers.Conv2D):
            raise TypeError("conv_layer must be a tf.keras.layers.Conv2D")

        kernel, bias = conv_layer.get_weights()
        kh, kw, c_in, c_out = kernel.shape
        stride_h, stride_w = conv_layer.strides
        padding = conv_layer.padding

        H_in, W_in, C_in = input_shape
        assert C_in == c_in

        if padding == "same":
            H_out = int(np.ceil(H_in / stride_h))
            W_out = int(np.ceil(W_in / stride_w))
            pad_along_height = max((H_out - 1) * stride_h + kh - H_in, 0)
            pad_along_width = max((W_out - 1) * stride_w + kw - W_in, 0)
            pad_top = pad_along_height // 2
            pad_left = pad_along_width // 2
        elif padding == "valid":
            H_out = (H_in - kh) // stride_h + 1
            W_out = (W_in - kw) // stride_w + 1
            pad_top = pad_left = 0
        else:
            raise ValueError(f"Unsupported padding mode: {padding}")

        in_dim = H_in * W_in * C_in
        out_dim = H_out * W_out * c_out

        W_dense = np.zeros((out_dim, in_dim), dtype=np.float64)
        b_dense = np.zeros((out_dim,), dtype=np.float64)

        for oh in range(H_out):
            for ow in range(W_out):
                for oc in range(c_out):
                    row = (oh * W_out + ow) * c_out + oc
                    b_dense[row] = bias[oc]
                    for kh_idx in range(kh):
                        for kw_idx in range(kw):
                            ih = oh * stride_h + kh_idx - pad_top
                            iw = ow * stride_w + kw_idx - pad_left
                            if ih < 0 or ih >= H_in or iw < 0 or iw >= W_in:
                                continue
                            for ic in range(c_in):
                                col = (ih * W_in + iw) * C_in + ic
                                W_dense[row, col] = kernel[kh_idx, kw_idx, ic, oc]

        return W_dense, b_dense

    def load_cnn_full_from_path(self, path: str):
        """
        Load a Keras CNN and convert it into an equivalent fully-connected DNN
        (all Conv2D layers expanded to Dense using _conv2d_to_dense_matrix).

        Limitations:
        - Supports Conv2D, ReLU/linear activations, Flatten, Dense.
        - MaxPool, AveragePool, Global*Pooling and other nonlinear layers are
          not handled and will raise for now.
        - Intended for small CNNs as defined in cnn_models.py.
        """
        keras_model = tf.keras.models.load_model(path)

        input_shape = keras_model.input_shape[1:]  # (H, W, C) or (D,)
        if len(input_shape) == 1:
            # Already flat, treat as standard DNN
            self.model = keras_model
            return

        # We'll build a Sequential fully-connected model layer by layer.
        flat_input_dim = int(np.prod(input_shape))
        fc_layers = []

        current_shape = input_shape
        first_layer = True

        for layer in keras_model.layers:
            if isinstance(layer, tf.keras.layers.Conv2D):
                H_in, W_in, C_in = current_shape
                W_conv, b_conv = self._conv2d_to_dense_matrix(layer, current_shape)
                out_dim = W_conv.shape[0]
                dense_layer = Dense(out_dim, activation="relu", name=f"fc_from_{layer.name}")
                if first_layer:
                    fc_layers.append(Input(shape=(flat_input_dim,)))
                    first_layer = False
                fc_layers.append(dense_layer)
                # We need a temporary model to assign weights
                tmp_model = Sequential(fc_layers)
                tmp_model.layers[-1].set_weights([W_conv, b_conv])
                # Update current_shape to flattened conv output
                current_shape = (out_dim,)
            elif isinstance(layer, tf.keras.layers.Flatten):
                # Flatten is implicitly handled by the fully-connected representation.
                if len(current_shape) != 1:
                    current_shape = (int(np.prod(current_shape)),)
                continue
            elif isinstance(layer, tf.keras.layers.Dense):
                W, b = layer.get_weights()
                out_units = W.shape[1]
                activation = layer.activation
                act_name = None
                if activation == tf.keras.activations.relu:
                    act_name = "relu"
                elif activation == tf.keras.activations.linear or activation is None:
                    act_name = None
                else:
                    # For now keep as linear and rely on external handling if needed.
                    act_name = None

                dense_layer = Dense(out_units, activation=act_name, name=f"fc_from_{layer.name}")
                if first_layer:
                    fc_layers.append(Input(shape=(flat_input_dim,)))
                    first_layer = False
                fc_layers.append(dense_layer)
                tmp_model = Sequential(fc_layers)
                tmp_model.layers[-1].set_weights([W.astype(np.float64), b.astype(np.float64)])
                current_shape = (out_units,)
            elif isinstance(layer, tf.keras.layers.MaxPooling2D) or \
                 isinstance(layer, tf.keras.layers.AveragePooling2D) or \
                 isinstance(layer, tf.keras.layers.GlobalAveragePooling2D) or \
                 isinstance(layer, tf.keras.layers.GlobalMaxPooling2D):
                raise NotImplementedError(
                    f"Pooling layers like {layer.__class__.__name__} are not yet supported "
                    "in the full CNN -> Dense conversion. Please remove/replace pooling "
                    "or restrict attacks to the Flatten+Dense tail."
                )
            else:
                # Skip unsupported / purely functional layers (Dropout, BatchNorm, etc.)
                continue

        if not fc_layers:
            raise ValueError("No compatible layers found to build a fully-connected equivalent model.")

        self.model = Sequential(fc_layers)

    ###
    # Generic helpers for Dense-only "tail" models (e.g., CNN Flatten + Dense)
    ###

    def load_from_dense_layers(self, dense_layers, input_dim):
        """
        Initialize internal linear layers list from a sequence of Keras Dense layers.

        This is mainly used to attack the Flatten+Dense tail of a CNN as if it were
        a standalone fully-connected DNN.
        """
        self.layers = []
        prev_dim = input_dim
        for i, layer in enumerate(dense_layers):
            W, b = layer.get_weights()
            assert W.shape[0] == prev_dim
            self.layers.append((W.astype(np.float64), b.astype(np.float64)))
            prev_dim = W.shape[1]
        self.nr_layers = len(self.layers)
        self.input_dim = input_dim

    def load_cnn_dense_tail_from_path(self, path: str):
        """
        Load a Keras CNN model and extract its Flatten+Dense tail as a pure DNN.

        This allows reusing the existing DNN attack pipeline on the last few
        fully-connected layers of a CNN.
        """
        keras_model = tf.keras.models.load_model(path)

        # Find the first Flatten layer
        flatten_layer = None
        for layer in keras_model.layers:
            if isinstance(layer, tf.keras.layers.Flatten):
                flatten_layer = layer
                break
        if flatten_layer is None:
            raise ValueError("CNN model must contain a Flatten layer to extract Dense tail.")

        # Build feature extractor from input to flatten output
        feature_extractor = tf.keras.Model(
            inputs=keras_model.input,
            outputs=flatten_layer.output,
            name="feature_extractor",
        )

        # Determine feature dimension
        dummy_input_shape = keras_model.input_shape
        x_dummy = np.zeros((1,) + tuple(dummy_input_shape[1:]), dtype=np.float64)
        z_dummy = feature_extractor.predict(x_dummy)
        in_dim = int(np.prod(z_dummy.shape[1:]))

        # Collect Dense layers after Flatten
        dense_layers = []
        start_collect = False
        for layer in keras_model.layers:
            if layer is flatten_layer:
                start_collect = True
                continue
            if start_collect and isinstance(layer, tf.keras.layers.Dense):
                dense_layers.append(layer)

        if not dense_layers:
            raise ValueError("No Dense layers found after Flatten in CNN model.")

        # Build a pure Dense DNN (no Input layer) so get_layer(0) has .weights and
        # get_input_dimension() / get_neurons() etc. work. First layer uses input_shape=(in_dim,).
        self.model = Sequential()
        for i, layer in enumerate(dense_layers):
            W, b = layer.get_weights()
            units = W.shape[1]
            activation = layer.activation
            act_name = None
            if activation == tf.keras.activations.relu:
                act_name = "relu"
            elif activation == tf.keras.activations.linear or activation is None:
                act_name = None
            if i == 0:
                dense = Dense(units, input_shape=(in_dim,), activation=act_name, name=f"dense_tail_{i}")
            else:
                dense = Dense(units, activation=act_name, name=f"dense_tail_{i}")
            self.model.add(dense)
            self.model.layers[-1].set_weights([W.astype(np.float64), b.astype(np.float64)])

    def F(self, x):
        """
        Forward oracle for the currently loaded model.

        If a CNN Dense tail has been loaded, x is assumed to be a raw input
        (image flattened or shaped according to the original CNN input), and
        we apply feature_extractor first, then the Dense tail. Otherwise we fall
        back to the original self.model forward.
        """
        if hasattr(self, "feature_extractor") and self.layers:
            # x may come as 1D; reshape according to original input if needed
            x_arr = np.array(x, dtype=np.float64)
            if x_arr.ndim == 1:
                # assume original CNN input shape minus batch dimension
                in_shape = self.feature_extractor.input_shape[1:]
                x_arr = x_arr.reshape((1,) + tuple(in_shape))
            elif x_arr.ndim == 2 and x_arr.shape[0] == 1:
                pass
            else:
                # best effort: treat as single batch
                x_arr = x_arr.reshape((1,) + tuple(self.feature_extractor.input_shape[1:]))

            z = self.feature_extractor.predict(x_arr)[0].reshape(-1)
            # Apply Dense tail
            for W, b in self.layers:
                z = W.T @ z + b
                # Note: last layer is assumed linear; ReLU if present is already
                # encoded in the original model weights/activations.
            return z

        # Fallback to original behaviour (fully-connected Sequential self.model)
        assert self.model is not None
        x_arr = np.array(x, dtype=np.float64).reshape((1, -1))
        y = self.model.predict(x_arr)[0]
        return y

    ###
    # DNN - instances
    ###

    def create_random_instance(self, activation='relu', nr_hidden_layers=1, nr_outputs=4,nr_inputs=2):
        '''
        Create a (nerfed) real DNN based on some training data.
        '''
        DIABETE_DB = 'DB/pima-indians-diabetes.data.csv'
        assert nr_hidden_layers >= 1
        assert nr_inputs <= 6 # To be refined.

        # load the dataset
        dataset = loadtxt(DIABETE_DB, delimiter=',')
        X = dataset[:,0:nr_inputs] # input: N dim (pour le moment)
        y = dataset[:,5:] # output: 4 dims
        self.model = Sequential()
        self.model.add(Dense(nr_inputs-1, input_shape=(nr_inputs,), activation=activation, name='hidden0'))
        for i in range(nr_hidden_layers-1):
            self.model.add(Dense(nr_inputs-1, activation=activation, name='hidden%d' % (i+1)))
        self.model.add(Dense(nr_outputs, activation=None, name='output'))
        self.model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy']) # compile the keras model
        self.model.fit(X, y, epochs=100, batch_size=10)

    ###
    # 6x - Inspired from Navigating the Deep: Signature Extraction on Deep Neural Networks - Peyrin et al.
    #      https://arxiv.org/pdf/2506.17047 - Table 1 & Table 6
    ###

    def create_static_instance_HL62(self):
        '''
        From: CIFAR10-3072-8(8)-1 (I) [ Eurocrypt 2026 ]
        Model: 3072x8^(8)x10 (Contractive)
        '''

        self.model = Sequential([
            Input(shape=(3072,)),
            Dense(8, activation='relu', name='hidden0'),
            Dense(8, activation='relu', name='hidden1'),
            Dense(8, activation='relu', name='hidden2'),
            Dense(8, activation='relu', name='hidden3'),
            Dense(8, activation='relu', name='hidden4'),
            Dense(8, activation='relu', name='hidden5'),
            Dense(8, activation='relu', name='hidden6'),
            Dense(8, activation='relu', name='hidden7'),
            Dense(10, activation=None, name="output")
        ])

        MODELS_DIR = 'models/eurocrypt_2026'
        f = open(os.path.join(*[MODELS_DIR, 'cifar10_narrow_model_3072x8(8)x10.pkl']),'rb')
        weights = pickle.load(f)
        f.close()

        self.model.set_weights(weights)
        # This model is accurate at around ~0.2502 which is extremely bad as expected
        def test():
            '''
            --- Test des 5 premiers vecteurs de la base canonique ---
            e_0 -> Logits: [-1.9988  1.0727 -0.4221  0.2895 -0.1021 -0.3566  0.6232  0.0162 -1.3656  0.8073]
            e_1 -> Logits: [-1.9972  1.0728 -0.4221  0.2883 -0.1027 -0.3576  0.6226  0.0163 -1.3647  0.809 ]
            e_2 -> Logits: [-1.9972  1.0728 -0.4221  0.2883 -0.1027 -0.3576  0.6226  0.0163 -1.3647  0.809 ]
            e_3 -> Logits: [-1.9988  1.0727 -0.4221  0.2894 -0.1021 -0.3567  0.6231  0.0162 -1.3656  0.8074]
            e_4 -> Logits: [-1.9977  1.0728 -0.4221  0.2887 -0.1025 -0.3572  0.6228  0.0162 -1.365  0.8084]
            '''
            dnn = booster.create_instance62()
            for i in range(5):
                ei = [0.0]*3072
                ei[i] = 1
                y = self.F(ei)
                print(list(y))
                c = np.array([0.0]*10)
                booster.F(dnn, np.array(ei,dtype=np.float64), c)
                print(c)

        # ~ test()
        # ~ exit(1)

    def create_static_instance_HL61(self):
        '''
        From: MNIST-784-16(8)-1 (III) [ Eurocrypt 2026 ]
        Model: 784x16^(8)x10 (Contractive)
        '''

        self.model = Sequential([
            Input(shape=(784,)),
            Dense(16, activation='relu', name='hidden0'),
            Dense(16, activation='relu', name='hidden1'),
            Dense(16, activation='relu', name='hidden2'),
            Dense(16, activation='relu', name='hidden3'),
            Dense(16, activation='relu', name='hidden4'),
            Dense(16, activation='relu', name='hidden5'),
            Dense(16, activation='relu', name='hidden6'),
            Dense(16, activation='relu', name='hidden7'),
            Dense(10, activation=None, name="output")
        ])

        MODELS_DIR = 'models/eurocrypt_2026'
        f = open(os.path.join(*[MODELS_DIR, 'mnist_narrow_model_784x16(8)x10.pkl']),'rb')
        weights = pickle.load(f)
        f.close()

        self.model.set_weights(weights)
        # This model is accurate at around ~0.92 which is decent.
        def test():
            '''
            --- Test des 5 premiers vecteurs de la base canonique ---
            e_0 -> Logits: [-0.3757  0.7506 -0.5473 -1.0309  0.5274 -0.1171 -0.3327 -0.3918 -0.3989 -0.513 ]
            e_1 -> Logits: [-0.8987  0.1285 -0.7379 -1.0533  0.7999 -0.2055 -0.505  -0.3615 -0.2196 -0.1818]
            e_2 -> Logits: [-1.2413  0.0589 -0.4045 -0.5782  0.5904 -0.3042 -1.6696  0.2635 -0.1588  0.5287]
            e_3 -> Logits: [-0.5593  0.3019 -0.5541 -0.8147  0.5012 -0.0813 -0.7686 -0.3185 -0.3808 -0.1809]
            e_4 -> Logits: [-0.7174  0.3404 -0.5254 -0.5141  0.2672 -0.0378 -1.4289 -0.1249 -0.2821  0.1833]
            '''
            dnn = booster.create_instance61()
            for i in range(5):
                ei = [0.0]*784
                ei[i] = 1
                y = self.F(ei)
                print(list(y))
                c = np.array([0.0]*10)
                booster.F(dnn, np.array(ei,dtype=np.float64), c)
                print(c)

        # ~ test()
        # ~ exit(1)

    def create_static_instance_HL60(self):
        '''
        From MNIST-784-8(8)-1 (II) [ Eurocrypt 2026 ]
        Model: 784x8^(8)x10 (Contractive)
        '''

        self.model = Sequential([
            Input(shape=(784,)),
            Dense(8, activation='relu', name='hidden0'),
            Dense(8, activation='relu', name='hidden1'),
            Dense(8, activation='relu', name='hidden2'),
            Dense(8, activation='relu', name='hidden3'),
            Dense(8, activation='relu', name='hidden4'),
            Dense(8, activation='relu', name='hidden5'),
            Dense(8, activation='relu', name='hidden6'),
            Dense(8, activation='relu', name='hidden7'),
            Dense(10, activation=None, name="output")
        ])

        MODELS_DIR = 'models/eurocrypt_2026'
        f = open(os.path.join(*[MODELS_DIR, 'mnist_narrow_model_784x8(8)x10.pkl']),'rb')
        weights = pickle.load(f)
        f.close()

        self.model.set_weights(weights)
        # This model is accurate at around ~0.9 which is decent.
        def test():
            '''
            --- Test des 5 premiers vecteurs de la base canonique ---
            e_0 -> Logits: [-0.5115 -1.7475  1.3607 -0.4324  0.4051  0.2817  0.5954  2.1205  0.9826 -0.0228]
            e_1 -> Logits: [-0.6984 -1.5085  1.2919 -0.3639  0.1939  0.2256  0.2568  2.0666  0.9362 -0.0322]
            e_2 -> Logits: [-0.5653 -1.7262  1.3729 -0.388   0.2619  0.2627  0.4603  2.0828  0.9599 -0.0918]
            e_3 -> Logits: [-0.7743 -1.3722  1.2363 -0.3384  0.1541  0.2633  0.1276  2.1442  1.0053  0.0243]
            e_4 -> Logits: [-0.8926 -1.4117  1.2821 -0.3468 -0.0031  0.0899  0.0357  1.9289  0.8075 -0.1525]
            '''
            dnn = booster.create_instance60()
            for i in range(5):
                ei = [0.0]*784
                ei[i] = 1
                y = self.F(ei)
                print(list(y))
                c = np.array([0.0]*10)
                booster.F(dnn, np.array(ei,dtype=np.float64), c)
                print(c)

        # ~ test()
        # ~ exit(1)

    ###
    # 5x - Ripped from publications
    ###

    def create_static_instance_HL52(self):
        '''
        8-deep DNN - LP coefficients - GeLU/None
        Model: 3072x256^(8)x10 (Contractive)
        '''
        self.model = Sequential(
            [
                Input(shape=(3072,)),
                Dense(256, activation="gelu", name="hidden0"),
                Dense(256, activation="gelu", name="hidden1"),
                Dense(256, activation="gelu", name="hidden2"),
                Dense(256, activation="relu", name="hidden3"),
                Dense(256, activation="relu", name="hidden4"),
                Dense(256, activation="relu", name="hidden5"),
                Dense(256, activation="relu", name="hidden6"),
                Dense(256, activation="relu", name="hidden7"),
                Dense(10, activation=None, name="output"),
            ])

        MODELS_DIR = 'models/eurocrypt_2024'
        f = open(os.path.join(*[MODELS_DIR, 'cifar10_rgb_8x256.h5.pkl']),'rb')
        H = pickle.load(f)
        f.close()

        assert len(H) == 9
        H0 = [ H[0][0], H[0][1] ]
        H1 = [ H[1][0], H[1][1] ]
        H2 = [ H[2][0], H[2][1] ]
        H3 = [ H[3][0], H[3][1] ]
        H4 = [ H[4][0], H[4][1] ]
        H5 = [ H[5][0], H[5][1] ]
        H6 = [ H[6][0], H[6][1] ]
        H7 = [ H[7][0], H[7][1] ]
        Out = [ H[8][0], H[8][1] ]

        self.model.get_layer("hidden0").set_weights(H0)
        self.model.get_layer("hidden1").set_weights(H1)
        self.model.get_layer("hidden2").set_weights(H2)
        self.model.get_layer("hidden3").set_weights(H3)
        self.model.get_layer("hidden4").set_weights(H4)
        self.model.get_layer("hidden5").set_weights(H5)
        self.model.get_layer("hidden6").set_weights(H6)
        self.model.get_layer("hidden7").set_weights(H7)
        self.model.get_layer("output").set_weights(Out)

    def create_static_instance_HL51(self):
        '''
        3-deep DNN - LP coefficients - GeLU/None
        Model: 100x200^(3)x10 (Expansive)
        '''
        self.model = Sequential(
            [
                Input(shape=(100,)),
                Dense(200, activation="gelu", name="hidden0"),
                Dense(200, activation="relu", name="hidden1"),
                Dense(200, activation="gelu", name="hidden2"),
                Dense(10, activation=None, name="output"),
            ])

        MODELS_DIR = 'models/eurocrypt_2024'
        f = open(os.path.join(*[MODELS_DIR, 'unitary_100_200x3_10.h5.pkl']),'rb')
        H = pickle.load(f)
        f.close()

        assert len(H) == 4
        H0 = [ H[0][0], H[0][1] ]
        H1 = [ H[1][0], H[1][1] ]
        H2 = [ H[2][0], H[2][1] ]
        Out = [ H[3][0], H[3][1] ]

        self.model.get_layer("hidden0").set_weights(H0)
        self.model.get_layer("hidden1").set_weights(H1)
        self.model.get_layer("hidden2").set_weights(H2)
        self.model.get_layer("output").set_weights(Out)

    def create_static_instance_HL50(self):
        '''
        1-deep DNN - LP coefficients - GeLU/None
        Model: 784x128x1 (Contractive)
        '''
        self.model = Sequential(
            [
                Input(shape=(784,)),
                Dense(128, activation="gelu", name="hidden0"),
                Dense(1, activation=None, name="output"),
            ])

        MODELS_DIR = 'models/eurocrypt_2024'
        f = open(os.path.join(*[MODELS_DIR, 'unitary_784_128_1.h5.pkl']),'rb')
        H = pickle.load(f)
        f.close()

        assert len(H) == 2
        H0 = [ H[0][0], H[0][1] ]
        Out = [ H[1][0], H[1][1] ]

        self.model.get_layer("hidden0").set_weights(H0)
        self.model.get_layer("output").set_weights(Out)

    ###
    # 3x - small Expansive DNN trained using DB/pima-indians-diabetes.data.csv
    ###

    def create_static_instance_HL31(self): # Sigmoid
        '''
        3-deep DNN - LP coefficients - GeLU/None
        Model: 6x7^3x1 (Expansive)
        '''
        self.model = Sequential(
            [
                Input(shape=(6,)),
                Dense(7, activation="gelu", name="hidden0"),
                Dense(7, activation="gelu", name="hidden1"),
                Dense(7, activation="relu", name="hidden2"),
                Dense(1, activation=None, name="output"),
            ])

        # signature of H0: (using a1/a0)
        # -0.307574058030055 / -0.364514285576133 = 0.84379150612415331872 / 0.9103406569859935 / 0.9514914193375121
        # 0.724350450320765 / -0.016550458973491 = -43.76618506356607994075  # requires precision
        # 0.223931686010852 / 0.834266133841140 = 0.26841756716147945030 / -0.13065925445861203946
        # -0.560485165096693 / 0.867612113669555 = -0.64600892065248805157
        # -0.458378719777402 / 0.497876222237116 = -0.92066802812506454635 / -0.61494641874066917173
        # -0.394325772350834 / -1.201725170443270 = 0.32813307239406698372
        # 0.162814505729954 / 1.066178505265241 = 0.15270848636124909343

        # signature of H1: (using a1/a0)
        # -0.543386974054104 / -0.054955220153738 = 9.88781361504823946569
        # 0.134872337143828 / 0.261629972769894 = 0.51550797378421729155
        # -0.354452325309520 / -0.397762826045691 = 0.89111476010280577476
        # -0.341411694327846 / 0.541096244872523 = -0.63096297112222478400
        # -0.429240087078344 / 0.053133736142442 = -8.07848493709586784167
        # -0.457475372760193 / -0.594815544135782 = 0.76910460271321093592
        # -0.313251199519143 / 0.531324401264317 = -0.58956674824973921309

        H0  = [ np.array([ [-0.364514285576133, -0.016550458973491, 0.834266133841140, 0.867612113669555, 0.497876222237116, -1.201725170443270, 1.066178505265241],
                           [-0.307574058030055, 0.724350450320765, 0.223931686010852, -0.560485165096693, -0.458378719777402, -0.394325772350834, 0.162814505729954],
                           [-0.331832174212157, -0.329012517195424, -0.109004591067752, 0.281091585236011, -0.306167199840848, -0.059772694435371, -0.086947985446461],
                           [-0.346832214951634, 0.806125884151993, -0.036262683041158, 0.418404847730622, 0.188036215163604, -0.347419761431085, -0.184780993993923],
                           [-0.400404691968928, 0.209215800537994, -0.752613754042693, -0.540254785225311, 0.513778817823841, 0.588283614234877, 0.607607831347345],
                           [-0.157682475059363, 0.832750996976652, 0.538920692029193, 0.595135380766223, 0.008229342616544, -0.042178994281861, 0.459640879118886]], dtype=np.float64),
                     np.array([0.000000000000000, -0.158587544238259, -0.078305977405553, -0.110179206074845, -0.140897192738644, 0.145965074553752, -0.133938739201195], dtype=np.float64) ]

        H1  = [ np.array([ [-0.054955220153738, 0.261629972769894, -0.397762826045691, 0.541096244872523, 0.053133736142442, -0.594815544135782, 0.531324401264317],
                           [-0.543386974054104, 0.134872337143828, -0.354452325309520, -0.341411694327846, -0.429240087078344, -0.457475372760193, -0.313251199519143],
                           [0.099153396830777, 0.627319009476402, -0.189952435156466, -0.052944924589454, 0.267520454026569, 0.049727866660824, 0.679804396123644],
                           [-0.117287037985009, 0.193304901841733, -0.425574522848031, -0.572997606232877, 0.217838101820001, -0.276178848639639, 0.252809430185002],
                           [-0.200127284698410, 0.158467084442135, 0.554575532302857, 0.425471428862370, -0.003569312263654, 0.234821599342832, 0.234912825793393],
                           [-0.056971571145982, -0.566014380110662, 0.005238577226929, -0.068597265279489, -0.606935173704176, -0.105752584868401, -0.196208424898131],
                           [0.515462151035707, 0.338118541613264, -0.101193860766804, -0.418486830319384, 0.411733082312171, -0.263812673150041, -0.252164578599504]], dtype=np.float64),
                     np.array([0.119850993992151, -0.140945515808598, -0.145535006787700, 0.000000000000557, -0.302840562741104, -0.000000000000000, -0.209149673095082], dtype=np.float64) ]

        H2  = [ np.array([  [-0.038948992592797, 0.650274696391823, -0.005244877361111, 0.360493633995527, -0.246815259540481, 0.536814927664471, 0.323676740923352],
                            [0.065770860698267, -0.137513450960368, -0.105274101209005, -0.508214328230043, -0.318216614404950, 0.265809069792996, -0.403586677946718],
                            [-0.065096126113734, 0.458993458096924, -0.637321970898343, 0.127658217066018, -0.075355239443502, 0.031734932241023, -0.334294838573765],
                            [0.204642480718207, -0.487646126052444, 0.232851684976121, -0.096139424238013, -0.636889504351732, 0.627489257342427, -0.226658432482379],
                            [0.568323245118803, -0.461342398077924, 0.488399386658826, 0.513161306690250, 0.005412105003523, 0.328563401157875, -0.393751143073561],
                            [0.465650938669671, -0.465697852153614, 0.525967463572263, 0.313889804388744, -0.125999788761769, -0.049812187318096, 0.151397485583249],
                            [0.384293388649192, 0.537046190396605, -0.474347690597124, 0.092849485164492, -0.590774748990580, 0.306207607757518, 0.093472714419788]], dtype=np.float64),
                     np.array([-0.160813058075468, -0.035513152580514, 0.223060903783458, 0.010625291099394, 0.026436950193702, -0.128526548633461, -0.006351633615516], dtype=np.float64) ]

        Out =  [ np.array([[0.866855740854879],
                           [-0.499437417770906],
                           [-1.142539794983069],
                           [-0.398056327548938],
                           [-0.925312502553456],
                           [-0.554573430427390],
                           [-0.450585057937956]], dtype=np.float64),
                     np.array([0.022856740261577], dtype=np.float64) ]

        self.model.get_layer("hidden0").set_weights(H0)
        self.model.get_layer("hidden1").set_weights(H1)
        self.model.get_layer("hidden2").set_weights(H2)
        self.model.get_layer("output").set_weights(Out)

    # Note: Former --instance 10 from eurocrypt.sh
    def create_static_instance_HL30(self):
        '''
        3-deep DNN - LP coefficients (Manually crafted) - GeLU/None
        Model: 2x4x3^2x1 (~Expansive, not super clear)
        '''
        self.model = Sequential(
            [
                Input(shape=(2,)),
                Dense(4, activation="gelu", name="hidden0"),
                Dense(3, activation="relu", name="hidden1"),
                Dense(3, activation="relu", name="hidden2"),
                Dense(1, activation=None, name="output"),
            ])

        # signature of H0:
        # ----------------
        # 1.051 / -0.28 = -3.75357142857142857143
        # -0.1172 / 0.277 = -0.4231046931407942
        # 0.192 / 0.923 = 0.20801733477789815818
        # 0.289 / 0.341 = 0.84750733137829912023

        # b: ~0.60714285714285714286, 3.57400722021660649819, 1.19176598049837486457, -0.32258064516129032258

        # X0,X1 -> 4 neurones
        H0  = [  np.array( [["-0.28", "0.277", "0.923", "-0.341"],
                            ["1.051", "-0.1172", "0.192", "-0.289"]], dtype=np.float64),
                 np.array(["-0.17", "0.09", "0.22", "0.11"], dtype=np.float64)]

        # 4 neurones -> 3 neurones
        H1  = [  np.array( [["-0.30", "0.12", "-0.10"],
                            ["-0.10", "0.702", "-0.10"],
                            ["0.4", "-0.02", "-0.381"],
                            ["-0.8810", "0.7702", "-0.2810"]], dtype=np.float64),
                 np.array(["-1.11", "0.8", "0.122"], dtype=np.float64)]

        # 3 neurones -> 3 neurones
        H2  = [  np.array( [["-0.13247", "0.312", "-0.2783110"],
                  ["-0.123", "0.9952", "-0.23110"],
                  ["-0.78", "0.34349052", "-0.1103434"]], dtype=np.float64),
                  np.array(["-11", "-0.8", "5.122"], dtype=np.float64)]

        Out =  [  np.array( [["-7"], ["2"], ["-1.8"]], dtype=np.float64),
                  np.array(["1"], dtype=np.float64)]

        self.model.get_layer("hidden0").set_weights(H0)
        self.model.get_layer("hidden1").set_weights(H1)
        self.model.get_layer("hidden2").set_weights(H2)
        self.model.get_layer("output").set_weights(Out)

    ###
    # 2x - small Contractive DNN trained using:
    # - DB/pima-indians-diabetes.data.csv (22-24)
    # - Artificially generated data (25)
    # - UCI (26)
    ###

    def create_static_instance_HL27(self):
        '''
        1-deep DNN - LP coefficients - GeLU/None
        Model: 16x16^(8)x10 (Contractive)
        '''
        self.model = Sequential(
            [
                Input(shape=(16,)),
                Dense(16, activation='relu'),
                Dense(16, activation='relu'),
                Dense(16, activation='relu'),
                Dense(16, activation='relu'),
                Dense(16, activation='relu'),
                Dense(16, activation='relu'),
                Dense(16, activation='relu'),
                Dense(16, activation='relu'),
                Dense(26, activation=None, name="output"),
            ])

        MODELS_DIR = 'models/eurocrypt_2026'
        f = open(os.path.join(*[MODELS_DIR, 'uci_narrow_model_letter_16x16(8)x26.pkl']),'rb')
        weights = pickle.load(f)
        f.close()

        self.model.set_weights(weights)
        # This model is accurate at around ~0.8 which is decent.
        def test():
            '''
            --- Test des 5 premiers vecteurs de la base canonique ---
            e_0 -> Logits (5 premiers): [-0.3841 -9.4449  0.3722 -3.5765 -3.8687] ...
            e_1 -> Logits (5 premiers): [-0.5014 -5.121  -1.0943 -1.7379 -2.7032] ...
            e_2 -> Logits (5 premiers): [-0.8963 -5.3123 -0.8788 -1.7815 -1.2283] ...
            e_3 -> Logits (5 premiers): [-0.8868 -8.2318  0.6252 -5.3217 -2.4455] ...
            e_4 -> Logits (5 premiers): [-0.4495 -2.4371 -4.5841  1.6981 -3.1867] ...
            '''
            dnn = booster.create_instance27()
            for i in range(5):
                ei = [0.0]*16
                ei[i] = 1
                y = self.F(ei)
                print(list(y))
                c = np.array([0.0]*26)
                booster.F(dnn, np.array(ei,dtype=np.float64), c)
                print(c)

        # ~ test()
        # ~ exit(1)

    def create_static_instance_HL26(self):
        '''
        1-deep DNN - LP coefficients - GeLU/None
        Model: 64x8^(8)x10 (Contractive)
        '''
        self.model = Sequential(
            [
                Input(shape=(64,)),
                Dense(8, activation='relu'),
                Dense(8, activation='relu'),
                Dense(8, activation='relu'),
                Dense(8, activation='relu'),
                Dense(8, activation='relu'),
                Dense(8, activation='relu'),
                Dense(8, activation='relu'),
                Dense(8, activation='relu'),
                Dense(10, activation=None, name="output"),
            ])

        MODELS_DIR = 'models/eurocrypt_2026'
        f = open(os.path.join(*[MODELS_DIR, 'uci_narrow_model_64x8(8)x10.pkl']),'rb')
        weights = pickle.load(f)
        f.close()

        self.model.set_weights(weights)
        # This model is accurate at around ~0.9 which is decent.
        def test():
            '''
            --- Test des 5 premiers vecteurs de la base canonique ---
            e_0 -> Logits: [-5.2487  2.2476 -4.774  -2.2317  6.7092  2.7573  3.2297  2.9656 -0.3485  -0.565 ]
            e_1 -> Logits: [-15.1223   3.3001  -9.5098  -3.8615  12.4572   2.9173  10.0663   7.6599   0.2072  -3.2218]
            e_2 -> Logits: [-8.0109  2.6248 -5.887  -2.4704  7.9747  3.1745  4.2988  3.7927 -0.1206 -0.994 ]
            e_3 -> Logits: [-11.0114   2.9896  -6.7155  -2.4706   8.5215   2.9509   5.426    4.7603   0.5012  -1.6476]
            e_4 -> Logits: [-13.618    3.1066  -8.8617  -3.625   11.7179   3.0031   9.0237   6.9489   0.0242  -2.8051]
            '''
            dnn = booster.create_instance26()
            for i in range(5):
                ei = [0.0]*64
                ei[i] = 1
                y = self.F(ei)
                print(list(y))
                c = np.array([0.0]*10)
                booster.F(dnn, np.array(ei,dtype=np.float64), c)
                print(c)

        # ~ test()
        # ~ exit(1)

    def create_static_instance_HL25(self):
        '''
        1-deep DNN - LP coefficients - GeLU/None
        Model: 8x8^(8)x10 (Contractive)
        '''
        self.model = Sequential(
            [
                Input(shape=(8,)),
                Dense(8, activation='relu'),
                Dense(8, activation='relu'),
                Dense(8, activation='relu'),
                Dense(8, activation='relu'),
                Dense(8, activation='relu'),
                Dense(8, activation='relu'),
                Dense(8, activation='relu'),
                Dense(8, activation='relu'),
                Dense(10, activation=None, name="output"),
            ])

        MODELS_DIR = 'models/eurocrypt_2026'
        f = open(os.path.join(*[MODELS_DIR, 'artificial_8x8(8)x10.pkl']),'rb')
        weights = pickle.load(f)
        f.close()

        self.model.set_weights(weights)
        # This model is accurate at around ~0.9 which is decent.
        def test():
            '''
            --- Test des 5 premiers vecteurs de la base canonique ---
            e_0 -> Logits: [ 0.2586 -1.9866 -1.5064  0.8961  0.9793 -0.839  -0.2701 -0.4744 -0.8491 -0.4124]
            e_1 -> Logits: [ 0.0397 -1.6047 -0.9194 -0.7338  0.1532 -0.7234 -0.1696 -0.2152 -1.5324 -0.8523]
            e_2 -> Logits: [-0.2177 -1.3159 -0.9946  0.3279  0.3118 -0.7094 -0.1197 -0.2066 -1.4144 -0.2966]
            e_3 -> Logits: [ 0.1602 -1.7282 -1.1888 -0.0763  0.5756 -0.7203 -0.2507 -0.2384 -1.1167 -0.5671]
            e_4 -> Logits: [-1.2943 -0.302  -0.2536  0.7071 -0.8368 -0.7672  0.3895 -0.1832 -2.8354 -0.0695]
            '''
            dnn = booster.create_instance25()
            for i in range(5):
                ei = [0.0]*8
                ei[i] = 1
                y = self.F(ei)
                print(list(y))
                c = np.array([0.0]*10)
                booster.F(dnn, np.array(ei,dtype=np.float64), c)
                print(c)

        # ~ test()
        # ~ exit(1)

    def create_static_instance_HL24(self):
        '''
        5-deep DNN - LP coefficients - GeLU/None
        Model: 6x6^5x4 (Contractive)
        '''
        self.model = Sequential(
            [
                Input(shape=(6,)),
                Dense(6, activation="gelu", name="hidden0"),
                Dense(6, activation="gelu", name="hidden1"),
                Dense(6, activation="gelu", name="hidden2"),
                Dense(6, activation="relu", name="hidden3"),
                Dense(6, activation="relu", name="hidden4"),
                Dense(4, activation=None, name="output"),
            ])

        M0 = [
          [-0.213373905130074, -0.073493526936001, 0.249382709949632, 0.067616981820709, 0.438377472507622, 0.054806903091965],
          [-0.607363523860970, 0.398362246857612, -0.320336193740754, 0.328008281653575, -0.642971150425111, 0.212489200349509],
          [-0.286055871936135, -0.329490338502709, -0.001941908827938, 0.199453925473203, -0.186943414700104, 0.295427359164677],
          [-0.573313366668734, 0.069320986478585, -0.330775122000965, 0.448511591574188, -0.207375338569389, -0.127826542575766],
          [-0.272851459328955, 0.044846849181313, -0.080519828372449, -0.705005447566694, 0.391538042549802, -0.131636568045479],
          [0.546301492365883, -0.602676542290684, -0.498985103831738, 0.295455690425375, 0.079775289913739, 0.667611151351428]
        ]
        B0 = [0.000000000000000, -0.076700131499349, -0.000000000000000, -0.061627938925210, -0.045244616058978, 0.078101509525365]
        M1 = [
          [0.001655214791844, 0.105229773558193, -0.699226096120987, 0.657913707475438, 0.458801570598736, -0.108822179238792],
          [0.205074557468730, 0.722413656894344, 0.135201793977533, -0.609047862865928, 0.520826328032407, 0.092283196553528],
          [0.664242820293456, -0.599855899556563, -0.083178420729030, 0.596862316187006, -0.449604920841594, 0.648154515445221],
          [-0.107316585435987, -0.359532211901112, 0.447224762100972, -0.093619789347342, 0.275346027765212, 0.408848070132539],
          [0.714750145173666, -0.668422087679767, 0.232600948174087, 0.547653633230955, 0.240401641589191, 0.601340347751390],
          [0.702724878185573, -0.188053239221412, -0.427324988879336, 0.318836721746495, -0.131949777970045, -0.236503457912730]
        ]
        B1 = [0.074376221093295, 0.022158266713637, 0.003310943808190, 0.021388447723324, -0.067289390168375, -0.065985216923107]
        M2 = [
          [-0.273726699360233, -0.646564513771556, -0.592820524702178, -0.313281365761993, -0.553707413624029, 0.530180681946210],
          [0.132071664538689, -0.158285178208465, -0.472972702084586, 0.301114177140547, 0.123819949900315, 0.225671527322109],
          [-0.148806355387418, -0.106840887298597, -0.228100927913066, -0.260528806277181, 0.533786364840727, -0.359781922710815],
          [0.251699626238400, -0.271381310204444, -0.600976051486597, -0.251564306987031, 0.603191538734392, 0.013037740966007],
          [0.319086535246334, 0.372562647539382, 0.197947159101195, 0.049008868838899, 0.611737117510017, -0.261985452429648],
          [-0.161018972980800, 0.088066532845759, 0.241916158572491, -0.708060156777855, 0.437270694773349, -0.496582009367793]
        ]
        B2 = [-0.067981402220970, -0.033994055820423, -0.039937334901110, -0.005931059382920, 0.151377089726576, 0.083325947424795]
        M3 = [
          [0.358969807164124, -0.581578140227726, -0.404404897802499, -0.191141645189676, 0.453843578870889, 0.260357470892755],
          [0.666484073501159, -0.252728429186279, -0.744976061631656, -0.285178905386409, -0.219832057893342, 0.169935349573763],
          [-0.078650709745560, -0.158858461152945, 0.640324615185080, -0.311299950232371, -0.308615287922699, -0.320767687623587],
          [0.497762084501749, -0.474717911463970, 0.005474937126415, 0.445027456028853, -0.056541514251623, -0.585799111572753],
          [0.052531990029672, 0.355220349300361, 0.195214653599298, -0.162174131666341, -0.724680306242812, 0.488731956775692],
          [-0.691589181895892, -0.746036861244298, 0.754234605671401, 0.498605551879081, 0.396315336491994, 0.412018746238362]
        ]
        B3 = [-0.032810421522028, -0.051551426109591, 0.049388928433385, 0.126615386951649, 0.010926494728095, 0.104325995433349]
        M4 = [
          [0.051380155834198, 0.090966620174841, -0.590265278269419, 0.001466269072157, 0.555874475834365, 0.143353439380118],
          [0.413512436079111, 0.177128150751086, 0.410769935766667, -0.336065657984138, 0.622138014428379, 0.098667877500054],
          [0.064472334868044, -0.320458036258134, 0.469705932349458, 0.287943100546517, 0.697008147484941, -0.239898436605714],
          [0.072874847389195, 0.292209615338395, 0.705894366214140, -0.170536364381585, -0.369130155734583, -0.636465269891800],
          [-0.214680247573929, 0.228938779581164, -0.151736949831174, -0.369917955041348, 0.166730603431662, 0.426458433348683],
          [-0.366148434722788, 0.239335982250367, 0.635546368409554, -0.264397133865574, -0.319971704061848, 0.005758866811107]
        ]
        B4 = [-0.092557764665455, 0.040548641933801, 0.148468110219885, -0.159107687664975, 0.039167886900137, -0.094747253911956]
        M5 = [
          [-0.964546198387410, 0.099157618774046, -0.418978543618910, 0.593791889551173],
          [-0.054491575200962, 0.588504233635188, 0.420787981004306, 0.257673872646419],
          [0.198453755542334, 0.118122159659625, 0.698620867406156, -0.509816856319819],
          [-0.678866246090178, 0.130762328749380, -0.704026891422970, -0.342686692159616],
          [0.465926292476442, -0.559204473385631, -0.394550979998945, 0.655656803271868],
          [-0.464642618315329, -0.661881559969206, -0.177279792056412, 0.706343159270835]
        ]
        B5 = [0.194238030804490, 0.255382616244964, 0.061968738498950, 0.064035203763775]

        H0  = [  np.array(M0, dtype=np.float64),
                 np.array(B0, dtype=np.float64)]

        H1  = [  np.array(M1, dtype=np.float64),
                 np.array(B1, dtype=np.float64)]

        H2  = [  np.array(M2, dtype=np.float64),
                 np.array(B2, dtype=np.float64)]

        H3  = [  np.array(M3, dtype=np.float64),
                 np.array(B3, dtype=np.float64)]

        H4 =  [  np.array(M4, dtype=np.float64),
                 np.array(B4, dtype=np.float64)]

        Out = [  np.array(M5, dtype=np.float64),
                 np.array(B5, dtype=np.float64)]

        self.model.get_layer("hidden0").set_weights(H0)
        self.model.get_layer("hidden1").set_weights(H1)
        self.model.get_layer("hidden2").set_weights(H2)
        self.model.get_layer("hidden3").set_weights(H3)
        self.model.get_layer("hidden4").set_weights(H4)
        self.model.get_layer("output").set_weights(Out)

    def create_static_instance_HL23(self): # Gelu
        '''
        3-deep DNN - LP coefficients - GeLU/None
        Model: 6x5^3x4 (Contractive)
        '''
        self.model = Sequential(
            [
                Input(shape=(6,)),
                Dense(5, activation="gelu", name="hidden0"),
                Dense(5, activation="gelu", name="hidden1"),
                Dense(5, activation="relu", name="hidden2"),
                Dense(4, activation=None, name="output"),
            ])

        M0 = [
          [-0.234305152683202, 0.008886778153739, 0.248745456849761, 0.274983095523381, 0.153240511297418],
          [-0.256806417888019, 0.288378392035146, 0.434217238038933, -0.283946127806711, -0.423143241802330],
          [-0.064445943888862, -0.558499102873846, -0.650460430331632, -0.679033161341667, 0.828108677974493],
          [0.573578775643473, 0.059482484684467, 0.339698588064807, 0.637230801744614, 0.600971476799846],
          [-0.727260523155768, -0.313792264507634, 0.628583615423753, 0.489572223161387, -0.268623784000670],
          [-0.364273113970563, -0.438098753814332, 0.564203850527879, 0.471790328402317, 0.550041654409006]
        ]
        B0 = [-0.079456949737126, -0.108145515426125, 0.077005240438927, 0.038039471522501, 0.268411596798976]
        M1 = [
          [-0.396003274907927, 0.277480176187655, 0.611632998384955, -0.296255464157211, 0.061994569713583],
          [-0.684306961952134, 0.091018344689671, 0.396766067350437, -0.492978451563648, 0.432052137138618],
          [-0.156839219806966, 0.096053219666319, -0.730098285459189, 0.016728140941623, -0.282232158569628],
          [-0.284006450104392, 0.375873317846164, -0.043012151045812, -0.246027045557695, 0.426762701394618],
          [-0.570620292122827, 0.518024435005962, -0.541529476019088, -0.155202028334236, -0.042530164632263]
        ]
        B1 = [0.031596516549840, 0.137794788124899, 0.007337208723927, -0.081817030979140, -0.138135133587889]
        M2 = [
          [0.766988651842106, -0.181426885522280, 0.026755383888127, -0.128180226846700, 0.753276833118661],
          [-0.641353585290110, -0.437422913048153, 0.897511003874978, 0.025042993512050, 0.393772566987624],
          [-0.147227492441963, 0.544715983542884, -0.637311269815764, -0.366944244411502, -0.195699405271489],
          [-0.003576750602677, 0.197607675466283, -0.381661623680887, -0.170841771013794, 0.692405002380385],
          [-0.589861871059759, 0.599292681082105, -0.421933817848845, 0.822397617413600, 0.617308246702401]
        ]
        B2 = [-0.008078418905344, -0.021593626521802, 0.176214059863029, 0.038276735810388, -0.110265779641645]
        M3 = [
          [-0.697673789536207, -0.669835566516485, 0.524223129254635, -0.196877756415551],
          [-0.728028848966283, -0.097721023033223, -0.100149763075498, 0.382129351043910],
          [0.174895278121735, -0.143682615206590, 0.635560433379469, -0.594420818649342],
          [-0.583237203318824, 0.512132672108154, 0.385457856238613, 0.224221333415949],
          [0.225978036093828, 0.301866132097461, -0.571616839265835, -0.668972059525413]
        ]
        B3 = [0.140770942547759, 0.446683763182120, 0.137203765178964, 0.014134038984796]

        H0  = [  np.array(M0, dtype=np.float64),
                 np.array(B0, dtype=np.float64)]

        H1  = [  np.array(M1, dtype=np.float64),
                 np.array(B1, dtype=np.float64)]

        H2  = [  np.array(M2, dtype=np.float64),
                  np.array(B2, dtype=np.float64)]

        Out  = [  np.array(M3, dtype=np.float64),
                  np.array(B3, dtype=np.float64)]

        self.model.get_layer("hidden0").set_weights(H0)
        self.model.get_layer("hidden1").set_weights(H1)
        self.model.get_layer("hidden2").set_weights(H2)
        self.model.get_layer("output").set_weights(Out)

    def create_static_instance_HL22(self): # Gelu
        '''
        4-deep DNN - LP coefficients - GeLU/None
        Model: 4x4^4x4 (Contractive)
        '''
        self.model = Sequential(
            [
                Input(shape=(4,)),
                Dense(4, activation="gelu", name="hidden0"),
                Dense(4, activation="gelu", name="hidden1"),
                Dense(4, activation="relu", name="hidden2"),
                Dense(4, activation="relu", name="hidden3"),
                Dense(4, activation=None, name="output"),
            ])

        M0 = [
          [0.165928774235475, -0.482466501752254, -0.527696303159544, 0.150346196475172],
          [-0.076811662909449, 0.003976100449223, -0.499780166172986, 0.786213077687808],
          [-0.798942808628127, 0.710320413096471, 0.656547031142775, -0.369370830138186],
          [0.139823186346143, -0.469656447702359, 0.715285303431892, -0.127241313806467]
        ]
        B0 = [-0.015453364406961, -0.012031618928275, 0.026811612401939, 0.028870081704469]

        M1 = [
          [0.376193890778626, -0.631172736091487, 0.530836688201018, 0.806965523412417],
          [-0.665881874548197, 0.785059939688256, 0.514039806180664, 0.745283682409901],
          [-0.492786393444326, -0.522597952373806, 0.171505842723070, -0.563366578227874],
          [0.453575680283075, -0.369211863551749, 0.158383545412757, -0.772531290583469]
        ]
        B1 = [0.017537189564669, -0.023752500623380, 0.031625501344308, -0.026379273982817]

        M2 = [
          [0.572706613779787, 0.545315271832032, -0.292207352406911, -0.293061641718224],
          [0.753566926130769, 0.762610476170945, 0.833561392130485, 0.483325738931033],
          [0.536860863535348, 0.005058494677961, -0.305239529573907, -0.053718845239457],
          [-0.442951559361461, -0.692143306754682, 0.283361444119123, -0.110227897843937]
        ]
        B2 = [0.032764644103744, -0.032292884585404, -0.024445095305641, 0.024827006228852]

        M3 = [
          [-0.578723445852026, -0.557615240667067, -0.496404257984570, 0.569173397149531],
          [-0.117221876832971, 0.193026173970508, -0.250741263889891, -0.524041012960521],
          [0.213869808836415, -0.379404861267082, 0.006857085955212, -0.442451939653835],
          [-0.178606152319593, -0.678994779980704, 0.643123212281319, 0.182543281173688]
        ]
        B3 = [0.000000000000000, 0.000000456012085, 0.000000000119928, 0.032530787108476]

        M4 = [
          [-0.428786845871726, -0.171604215549638, -0.693745183861969, -0.060893759978018],
          [-0.065712133399357, -0.845484766091921, -0.471901429929732, -0.354663436039785],
          [-0.774634445521532, -0.804062940964132, -0.162932695649506, -0.661741718466107],
          [0.261121793363096, 0.422886110493173, -0.141274702901007, 0.363547433205434]
        ]
        B4 = [0.031989393557278, -0.007756058170549, 0.000000000000000, -0.014306643895434]

        # X0,X1,X2,x3 -> 4 neurones
        H0  = [  np.array(M0, dtype=np.float64),
                 np.array(B0, dtype=np.float64)]

        # 4 neurones -> 4 neurones
        H1  = [  np.array(M1, dtype=np.float64),
                 np.array(B1, dtype=np.float64)]

        # 4 neurones -> 4 neurones
        H2  = [  np.array(M2, dtype=np.float64),
                  np.array(B2, dtype=np.float64)]

        # 4 neurones -> 4 neurones
        H3  = [  np.array(M3, dtype=np.float64),
                  np.array(B3, dtype=np.float64)]

        # 4 neurones -> Y0,Y1,Y2,Y3
        Out =  [  np.array(M4, dtype=np.float64),
                  np.array(B4, dtype=np.float64)]

        self.model.get_layer("hidden0").set_weights(H0)
        self.model.get_layer("hidden1").set_weights(H1)
        self.model.get_layer("hidden2").set_weights(H2)
        self.model.get_layer("hidden3").set_weights(H3)
        self.model.get_layer("output").set_weights(Out)

    ###
    # 0-10 - extra small Contractive DNN trained using DB/pima-indians-diabetes.data.csv
    ###

    def create_static_instance_HL4(self):
        '''
        3-deep DNN - LP coefficients - ReLu
        Model: 2x3^3x1 (Contractive)
        '''
        self.model = Sequential(
            [
                Input(shape=(2,)),
                Dense(3, activation="sigmoid", name="hidden0"),
                Dense(3, activation="gelu", name="hidden1"),
                Dense(3, activation="gelu", name="hidden2"),
                Dense(1, activation=None, name="output"),
            ])

        H0  = [ np.array([ [0.349166101292525, -0.938298320583159, -0.316564192031427],
                           [0.633286200433273, -0.320294211622542, -0.378458572851250],], dtype=np.float64),
                np.array(  [0.057113399718064, 0.101767586414505, -0.107540252070776], dtype=np.float64) ]

        H1  = [ np.array([ [-0.022215929427528, 0.832061518669894, 0.159802765236151],
                           [-0.661532115753156, 0.780638290595201, -0.920725817126226],
                           [-0.303884232979076, 0.687403727288290, -0.170568453206216]], dtype=np.float64),
                np.array([-0.005507841825771, 0.041096781352313, -0.014440586873217], dtype=np.float64) ]

        H2  = [ np.array([ [-0.184388361337235, -0.492754901374450, 0.551900030097840],
                           [0.709233887635220, 0.413756237118660, 0.891241111847707],
                           [0.592802278329021, 0.365404709964763, -0.290770379627101]], dtype=np.float64),
                np.array([0.002033473634300, -0.006808445402090, 0.007779208957721], dtype=np.float64) ]

        Out = [ np.array([[0.147314533464864],
                          [-0.536421592824882],
                          [1.184072524996662],], dtype=np.float64),
                np.array([-0.030493245429150], dtype=np.float64) ]

        self.model.get_layer("hidden0").set_weights(H0)
        self.model.get_layer("hidden1").set_weights(H1)
        self.model.get_layer("hidden2").set_weights(H2)
        self.model.get_layer("output").set_weights(Out)

    def create_static_instance_HL3(self):
        '''
        2-deep DNN - LP coefficients - ReLU
        Model: 2x3^2x2 (Contractive)
        '''

        self.model = Sequential(
            [
                Input(shape=(2,)),
                Dense(3, activation="relu", name="hidden0"),
                Dense(3, activation="relu", name="hidden1"),
                Dense(2, activation=None, name="output"),
            ])

        H0  = [ np.array([[ 1.1010447 , -0.77213562,  0.76090456],
                          [ 0.48287688,  1.09057424,  0.48179478]], dtype=np.float64),
                np.array([ 0.11460839,  0.20485735, -0.19398336], dtype=np.float64) ]

        H1  = [ np.array([[-0.66551108,  0.53057013,  0.64260218],
                          [-0.12561251, -0.6368745 , -0.98412715],
                          [ 0.85484781,  0.37443994, -0.33680277]], dtype=np.float64),
                np.array([-0.19365128, -0.20983963, -0.25256711], dtype=np.float64) ]

        Out =  [ np.array([[-0.77250916,  0.27947651],
                           [ 0.15880319, -0.23918633],
                           [ 0.55958872, -0.72604788]], dtype=np.float64),
                 np.array([-0.292759, -0.22770089], dtype=np.float64) ]

        self.model.get_layer("hidden0").set_weights(H0)
        self.model.get_layer("hidden1").set_weights(H1)
        self.model.get_layer("output").set_weights(Out)

    def create_static_instance_HL2(self):
        '''
        1-deep DNN - LP coefficients - ReLU
        Model: 2x3x1 (Expansive)
        '''
        self.model = Sequential(
            [
                Input(shape=(2,)),
                Dense(3, activation="gelu", name="hidden0"),
                Dense(1, activation=None, name="output"),
            ])

        H0  = [ np.array([ [0.180572094094854, 1.019879458313560, 0.339306166606839],
                           [-0.060868169175118, -0.542831478074713, -0.794461656569700]], dtype=np.float64),
                np.array([-0.070260445153381, -0.000000000000000, 0.000000000000000], dtype=np.float64) ]
        Out = [ np.array([[-0.802109410370502],
                          [-0.982584205461994],
                          [0.592751602773239],], dtype=np.float64),
                np.array([0.347727653011838], dtype=np.float64) ]

        self.model.get_layer("hidden0").set_weights(H0)
        self.model.get_layer("output").set_weights(Out)

    def create_static_instance_HL1(self):
        '''
        1-deep DNN - LP coefficients - ReLU
        Model: 2x3x2 (Contractive)
        '''
        self.model = Sequential(
            [
                Input(shape=(2,)),
                Dense(3, activation="relu", name="hidden0"),
                Dense(2, activation=None, name="output"),
            ])

        H0  = [ np.array([ [-0.18390995, 0.32111955, -0.22702459],
                           [-0.2988178, 0.62676257, 0.87296104] ], dtype=np.float64),
                np.array([0.0, 0.02070264, -0.02640095], dtype=np.float64) ]
        Out = [ np.array([ [0.34697866, 0.63652813],
                           [0.7813421, -0.5067726],
                           [0.36839473, 0.34597632]], dtype=np.float64),
                np.array([-0.26979113, -0.02600425], dtype=np.float64) ]
        self.model.get_layer("hidden0").set_weights(H0)
        self.model.get_layer("output").set_weights(Out)

    def create_static_instance_HL0(self):
        '''
        1-deep DNN - LP coefficients (manually crafted) - ReLU
        Model: 2x2x1 (Contractive)
        '''
        self.model = Sequential(
            [
                Input(shape=(2,)),
                Dense(2, activation="relu", name="hidden0"),
                Dense(1, activation=None, name="output"),
            ])

        H0  = [ np.array([["-0.28", "-0.1"],
                           ["1.051", "-0.2"]]),
                np.array(["-0.17", "1"]) ]

        Out =  [ np.array([ ["-9"], ["0"] ]),
                 np.array(["1"])]

        self.model.get_layer("hidden0").set_weights(H0)
        self.model.get_layer("output").set_weights(Out)


    ###
    # DNN - API
    ###

    def prepare_fast_F(self, dnn_ptr):
        if dnn_ptr:
            self.c_dnn = dnn_ptr
        else:
            print(f"[W] Booster is not loaded for instance {self.instance}")

    def F(self, X):
        '''
        Returns the output of the neuron network.
        '''
        assert self.model

        # Measures the number of DNN calls.
        stats.data_complexity += 1

        if self.c_dnn:
            Y = np.array([0.0]*self.get_output_dimension())
            booster.F(self.c_dnn, X, Y)
            return DnnPointFloat64(Y, dnnobj=self)

        Y = self.model(np.array([X]))
        return DnnPointFloat64(Y.numpy()[0], dnnobj=self)

    def get_nr_layers(self):
        """
        Return the number of layers of the network.
        """
        return len(self.model.layers)

    def get_layer(self, idx):
        """
        Return the idx layer object.
        """
        return self.model.get_layer(index=idx)

    def set_activation_function(self, i, activation):
        """
        Sets/changes the activation function of a specific layer i (by name).
        """

        layer = self.get_layer(i)
        if activation == "relu":
            layer.activation = tf.keras.activations.relu
        elif activation == "gelu":
            layer.activation = tf.keras.activations.gelu # unfortunately returns a float32
        elif activation == "selu":
            layer.activation = tf.keras.activations.selu
        elif activation == "silu":
            layer.activation = tf.keras.activations.silu
        elif activation == "sigmoid":
            layer.activation = tf.keras.activations.sigmoid
        elif activation == "linear":
            layer.activation = tf.keras.activations.linear
        elif activation == "softsign":
            layer.activation = tf.keras.activations.softsign
        elif activation == "tanh":
            layer.activation = tf.keras.activations.tanh
        elif activation == "softplus":
            layer.activation = tf.keras.activations.softplus
        elif activation == "mish":
            layer.activation = tf.keras.activations.mish
        elif activation == "elu":
            layer.activation = tf.keras.activations.elu
        else:
            raise RuntimeError("[!] Unhandled exception in set_activation_function()!")

        if self.c_dnn:
            booster.set_activation_function(self.c_dnn, i, activation)
            return

    def get_activation_function(self, i, as_str=False):
        """
        Return the activation function of a specific layer i or the
        name of the function if as_str is True.
        """
        layer = self.get_layer(i)
        if as_str:
            return layer.activation.__name__
        else:
            return layer.activation

    def get_layer_i_dimension(self, i):
        """
        Return the dimension of the layer,
        therefore the output dimension of the DNN.
        """
        layer = self.get_layer(i)
        return layer.weights[0].shape[0]

    def get_output_dimension(self):
        """
        Return the dimension of the last layer,
        therefore the output dimension of the DNN.
        """
        last = self.get_layer(-1)
        return last.units

    def get_input_dimension(self):
        """
        Return the dimension of the last layer,
        therefore the output dimension of the DNN.
        """
        last = self.get_layer(0)
        return last.weights[0].shape[0]

    def get_nr_neurons(self, layer_id):
        '''
        Provides the number of neurons for a given layer.
        '''
        requested_layer = self.get_layer(layer_id)
        if not requested_layer:
            return None
        Hi,Bi = requested_layer.get_weights()
        return len(Bi)

    def get_neurons(self, layer_id):
        '''
        Returns the neurons within a given layer.
        '''
        requested_layer = self.get_layer(layer_id)
        if not requested_layer:
            return None
        Hi,Bi = requested_layer.get_weights()
        nr_neurons = len(Bi)
        nis = []
        for neuron_id in range(nr_neurons):
            nis.append([list(Hi.T[neuron_id]), Bi[neuron_id]])
        return nis

    def get_neuron(self, layer_id, neuron_id):
        '''
        Returns the requested neurons ni at layer j.
        '''
        requested_layer = self.get_layer(layer_id)
        if not requested_layer:
            return None
        Hi,Bi = requested_layer.get_weights()
        return list(Hi.T[neuron_id]), Bi[neuron_id]

    def is_neuron_active_at_Xi(self, layer_id, neuron_id, Xi):
        r = self.get_neuron_output(Xi, layer_id, neuron_id, with_nonlinearity=True)
        if r > 0:
            return True, r
        else:
            return False, r

    def get_signatures(self, layer_id, lead=0, no_bj=False):
        '''
        Returns the signatures for a given layer (layer_id).
        This is going to be useful as a comparison with the signatures
        that we are generating.
        ''' # TODO: singleton design pattern.
            # TODO: ajouter le fait que la position du 1 est mouvante.
        requested_layer = self.get_layer(layer_id)
        if not requested_layer:
            return None
        Hi,Bi = requested_layer.get_weights()
        nr_neurons = len(Bi)
        sigs = []
        for i in range(nr_neurons):
            sig = [ 1 ]
            for j in range(1, len(Hi.T[i])):
                sig.append(Hi.T[i][j]/Hi.T[i][lead])
            if no_bj:
                sigs.append(sig)
            else:
                sigs.append((sig, Bi[i]/Hi.T[i][lead]))
        return sigs

    def get_distance_point_to_hyperplan(self, Xi, H):
        '''
        Returns the distance between point Xi and the hyperplan H.
        Note: At this point H is in in fact a neuron (ie: (Weights,Biases))
        '''

        assert len(H) == 2
        A,b = H
        assert len(A) == len(Xi)

        num = sum(A[i]*Xi[i] for i in range(len(Xi)))
        num += b
        num = np.abs(num)
        denom = self.point_from_list(A).norm()
        return num/denom

    def get_random_point_of_hyperplan2(self, signature, low_boundary=128, high_boundary=256):
        '''
        Being given an hyperplan (Sijk,bij) computes P such as
        P belongs to the hyperplan and P has coefficients in [0,boundary]
        '''
        mij, bj = signature
        sign = 1
        assert mij is not None
        if mij[-1] == 0:
            return None
        P = [ (-1)**(np.random.randint(2))*((high_boundary-low_boundary)*np.random.ranf() + low_boundary) for i in range(len(mij)-1) ]
        s=0
        for i in range(len(P)):
            s+= sign*P[i]*mij[i]
        s += sign*bj
        P.append(-sign*s/mij[-1])
        assert len(P) == len(mij)
        Xi = self.point_from_list(P)
        return Xi

    def get_random_point_of_hyperplan(self, signature, boundary=128):
        '''
        Being given an hyperplan (Sijk,bij) computes P such as
        P belongs to the hyperplan and P has coefficients in [0,boundary]
        '''
        mij, bj = signature
        assert mij is not None
        if mij[-1] == 0:
            return None
        P = [ ((-1)**(i)) * boundary*np.random.ranf() for i in range(len(mij)-1) ]
        s=0
        for i in range(len(P)):
            s+= P[i]*mij[i]
        P.append((-bj-s)/mij[-1])
        assert len(P) == len(mij)
        Xi = self.point_from_list(P)
        return Xi

    def is_in_NL_zone(self, Xi, threshold=1e-7, full_check=True):
        '''
        Returns True if the point is in the NL zone of a specific neuron,
        else otherwise.
        '''
        epsilon = 1e-7
        input_dimension = self.get_input_dimension() ##################################################################### BUG
        Ei = [ self.create_point(list(epsilon*self.get_Ei(i, input_dimension))) for i in range(input_dimension) ]
        df1_x0, df2_x0, df3_x0, _ = self.compute_differentials_order_1234(Xi, Ei[0]) # TODO: degager la derivee 4eme
        if full_check:
            nr_dims = input_dimension-1
        else:
            nr_dims = 1

        for i in range(nr_dims):

            df1_xi, df2_xi, df3_xi, _ = self.compute_differentials_order_1234(Xi, Ei[i+1]) # TODO: degager la derivee 4eme

            if df3_x0 == 0 or df2_x0 == 0:
                return False, 0

            if (df2_xi/df2_x0) < 0:
                return False, 0

            v0b = self.cbrt(df3_xi/df3_x0)
            v1b = self.sqrt(df2_xi/df2_x0)

            if v0b == 1.0 or v1b == 1.0:
                return False, 0

            delta0 = np.abs(v0b)-np.abs(v1b)
            delta = np.abs(delta0)
            if not delta < threshold:
                return False, 0

        return True, delta0

    def __get_random_point_next_to_hyperplan(self, signature, boundary=2048, distance=1, a=0, b=1):
        '''
        Internal routine.
        '''
        Xi = self.get_random_point_of_hyperplan(signature, boundary=boundary)
        EpsVectList = [ (b-a)*np.random.ranf() + a for i in range(len(Xi)) ]
        EpsVect = self.create_point(EpsVectList)
        return Xi + distance*EpsVect

    def get_random_point_next_to_hyperplan(self, signature, boundary=2048, distance=1, check_NL=False, check_NL_boundary=1e-7):
        '''
        Creates a point close to the hyperplan.
        This is mostly for simulating some approximate result.
        '''

        while 1:
            Xi = self.__get_random_point_next_to_hyperplan(signature, boundary=boundary, distance=distance)
            if not check_NL:
                return Xi
            ret, delta = self.is_in_NL_zone(Xi, threshold=check_NL_boundary, full_check=self.is_HP)
            if not ret:
                continue

            return Xi

    def get_neurons_output_from_layer(self, Xi, L):
        z = L(np.array([np.array(Xi)])).numpy()
        return z[0]

    def get_neuron_output_from_layer(self, Xi, L, ni):
        z = L(np.array([np.array(Xi)])).numpy()
        return z[0][ni]

    def get_neuron_output(self, Xi, li, ni, with_nonlinearity=False):
        if with_nonlinearity:
            L = self.get_layer(li)
            return self.get_neuron_output_from_layer(Xi, L, ni)
        else:
            nij = self.get_neuron(li, ni)
            return np.dot(nij[0],Xi) + nij[1]

    def get_neurons_output(self, Xi, li, with_nonlinearity=False):
        if with_nonlinearity:
            L = self.get_layer(li)
            return self.get_neurons_output_from_layer(Xi, L)
        else:
            nij_list = self.get_neurons(li)
            r = []
            for nij in nij_list:
                r.append(np.dot(nij[0],Xi) + nij[1])
            filtered_r = [ max(0,x) for x in r ]
            return filtered_r

    def is_neuron_active_at_Xi2(self, layer_id, neuron_id, Xi, threshold=2.5):
        r = self.get_neuron_output(Xi, layer_id, neuron_id, with_nonlinearity=True)
        if np.abs(r) > threshold:
            return True, r
        else:
            return False, r

    def get_neuron_state_around_Xi(self, Xi, li, ni):
        '''
        Returns the state (NL,L,0) of a neuron (layer:li,neuron_idx:ni)
        for input Xi.
        Note: This is completely empirical but works decently well as it
        is for instance 10 & 11.
        '''

        # 2 empirical parameters
        h = 1e-7
        threshold = 1e-4

        L = self.get_layer(li)
        def apply_F2(Xi,ni):
            z = L(np.array([np.array(Xi)])).numpy()
            r = z[0][ni]
            return r

        Ei = self.get_Ei(0, len(Xi))
        X0 = Xi
        X1 = Xi+h*Ei
        X2 = Xi+2*h*Ei
        Y0 = apply_F2(X0,ni)
        Y1 = apply_F2(X1,ni)
        Y2 = apply_F2(X2,ni)

        if np.abs(Y0) < threshold and np.abs(Y1) < threshold and np.abs(Y2) < threshold:
            return '0'

        dY1 = (Y1-Y0)/h
        dY2 = (Y2-Y1)/h
        if(np.abs((dY2-dY1)/h) < threshold):
            return 'L'
        else:
            return 'NL'

    ###
    # Points
    ###

    def point_from_list(self, L):
        return DnnPointFloat64(L, dnnobj=self)

    ###
    # Floats
    ###

    def sqrt(self, x):
        if x < 0:
            return 0.0*x
        return np.sqrt(x)

    def cbrt(self, x):
        return np.cbrt(x)
