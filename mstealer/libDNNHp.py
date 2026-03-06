#!/usr/bin/env python3

import sys
import os
import pickle
import jsonpickle
from mpmath import mp
mp.dps = 60
import numpy as np
from jsonpickle.handlers import BaseHandler

sys.path.append("./mstealer")
from libDNN import DnnAttack

from mstealer.stats import Stats
stats = Stats()

class MpmathMatrixHandler(BaseHandler):
    '''
    Provided by the almighty ChatGPT!
    Basically is a hack to convert mp.matrix into simpler objects.
    Doing so allows the object to be serialized.
    '''
    def flatten(self, obj, data):
        """
        Convert an mp.matrix into a list of strings
        """
        data['rows'] = [[str(x) for x in row] for row in obj.tolist()]
        return data

    def restore(self, data):
        """
        Creating an mp.matrix from the strings.
        """
        return mp.matrix([[mp.mpf(x) for x in row] for row in data['rows']])

# Register the jsonpickle handler
jsonpickle.handlers.register(mp.matrix, MpmathMatrixHandler)

###
# Activation functions
###

def mp_max(x,y):
    if x > y:
        return x
    else:
        return y

def tanh(v):
    """
    Basic activation function.
    """
    V = []
    for i in range(v.cols):
        V.append(mp.tanh(v[i]))
    return V

def ReLU(v):
    """
    Basic activation function.
    """
    V = []
    for i in range(v.cols):
        V.append(mp_max(0, v[i]))
    return V

def SiLU(v):
    """
    Basic activation function.
    """
    V = []
    for i in range(v.cols):
        V.append(v[i]/(1 + mp.exp(-v[i])))
    return V

def SoftSign(v):
    """
    Basic activation function.
    """
    V = []
    for i in range(v.cols):
        V.append(v[i] / (1 + mp.fabs(v[i])))
    return V

def Softplus(v):
    """
    Basic activation function.
    """
    V = []
    for i in range(v.cols):
        V.append(mp.log(1 + mp.exp(v[i])))
    return V

def mish(v):
    """
    Basic activation function.
    mish(x) = x * tanh(softplus(x))
    """

    def _softplus(x):
        return mp.log(1 + mp.exp(x))

    V = []
    for i in range(v.cols):
        V.append(v[i] * mp.tanh(_softplus(v[i])))
    return V

def SeLU(v):
    """
    Basic activation function.
    SELU(x)=scale∗(max(0,x)+min(0,α∗(exp(x)−1)))
    """
    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772848170429916717
    V = []
    for i in range(v.cols):
        if v[i] >= 0:
            V.append(scale * v[i])
        else:
            V.append(scale * alpha * (mp.exp(v[i]) - 1))
    return V

def ELU(v):
    """
    Basic activation function.
    SELU(x)=scale∗(max(0,x)+min(0,α∗(exp(x)−1))) with scale=1,alpha=1
    """
    V = []
    for i in range(v.cols):
        if v[i] >= 0:
            V.append(v[i])
        else:
            V.append((mp.exp(v[i]) - 1))
    return V

def Sigmoid(v):
    """
    Basic activation function.
    """
    V = []
    for i in range(v.cols):
        V.append(1/(1 + mp.exp(-v[i])))
    return V

def Identity(v):
    """
    Basic activation function.
    """
    V = []
    for i in range(v.cols):
        V.append(v[i])
    return V

def GeLU(v, approx=False):
    """
    Basic activation function.
    Note: Using the Tensorflow implementation.

    There are implementation differences:
    In PyTorch:
     gelu(x) = 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))
    In TensorFlow:
    gelu(x) = x * P(X <= x) where P(X) ~ N(0, 1), i.e. gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))

    Démo:    
    >>> gelu(2)
    1.9544997361036416
    >>> gelu2(2)
    1.954597694087775
    >>> gelu(1.1234435)
    0.976694151279483
    >>> gelu2(1.1234435)
    0.9765007329000778

    There is thus a difference of 10^-4 between both results.
    1. Everything related to GeLu() specifically will face the problem
    of imprecisions. ie: the ai recovery attack
    2. Conversely it allows you to guess the target implementation.
    """

    V = []
    for i in range(v.cols):
        if approx:
            z = 0.5 * v[i] * (1 + mp.tanh(mp.sqrt(2 / mp.pi) * (v[i] + 0.044715 * mp.power(v[i], 3))))
        else:
            # Note: 1.4142135623730951 is very close to mp.sqrt(2).
            # tensorflow & keras are using this constant directly.
            z = 0.5 * v[i] * (1.0 + mp.erf(v[i] / 1.4142135623730951))
        V.append(z)
    return V

activation_functions_dic = {
    'relu': ReLU,
    'sigmoid': Sigmoid,
    'gelu': GeLU,
    'silu': SiLU,
    'selu': SeLU,
    'elu': ELU,
    'mish': mish,
    'softplus': Softplus,
    'softsign': SoftSign,
    'tanh': tanh,
    'none': Identity,
    'linear': Identity,
}

class Layer:

    def __init__(self, name, M, B, activation=None):
        self.name = name
        self.M = M
        self.B = B
        try:
            if activation == None:
                activation = 'linear'
            self.set_activation_function(activation)
        except:
            print(f"[!] Unhandled activation function: {activation}")

    def get_activation_function(self, as_str=False):
        if as_str:
            return self.activation_name
        else:
            return self.activation

    def set_activation_function(self, activation):
            self.activation = activation_functions_dic[activation]
            self.activation_name = activation

    def get_weights(self):
        return self.M, self.B

    def __call__(self, X, with_nonlinearity=False):
        Y = X*self.M + self.B.T # Y is a row vector
        if with_nonlinearity:
            Y = mp.matrix(self.activation(Y)).T
        return Y


class DnnHP:

    def __init__(self):
        self.layers = []

    def get_nr_layers(self):
        return len(self.layers)

    def get_layer(self, idx):
        return self.layers[idx]

    def add_layer(self, name, M, B, activation=None):
        self.layers.append(Layer(name,M,B, activation=activation))

    def F(self, X):
        """
        Main method to compute an image.
        """
        for i, Li in enumerate(self.layers):
            Y = Li(X, with_nonlinearity=True)
            X = Y
        return Y


class DnnAttackHp(DnnAttack):

    def __init__(self, seed=42):
        self.set_seed(seed)
        super().__init__(seed)
        self.model = None
        self.is_HP = True

    ###
    # Display
    ###

    def display_point(self, name, P, prefix='',):
        print(f"{name} = ({P})")

    def __format_vector(self, V):
        L = []
        for v in V:
            L.append(f'{v}')
        s0 = '[ ' + ', '.join(L) + ' ]'
        return s0

    def display_vector(self, name, V):
        s = f'{name} = {self.__format_vector(V)}'
        print(s)

    def display_matrix(self, name, M):
        s = f'{name} = ['
        print(s)
        for m in M.tolist():
            print(f"{self.__format_vector(m)}")
        print(']\n')

    def display(self):
        '''
        Prints the parameter of a specific DNN.
        Note: By default, not all the decimals are printed.
        '''
        assert self.model

        print("\t--------- DNN -------------")
        for i in range(self.model.get_nr_layers()):
            Li = self.model.get_layer(i)
            Mi, Bi = Li.M, Li.B
            self.display_matrix(f'M{i}', Mi)
            self.display_vector(f'B{i}', Bi)
        print("\t---------------------------")

    ###
    # DNN - instances
    ###

    def dump_static_instance_into_C(self, modelname='cifar10_rgb_8x256.h5.pkl'):

        MODELS_DIR = 'models/eurocrypt_2024'
        f = open(os.path.join(*[MODELS_DIR, modelname]),'rb')
        H = pickle.load(f)
        f.close()

        def output_matrix(H, prefix='H0'):
            print(f"double {prefix}[{len(H)}][{len(H[0])}] = {{")
            for r in range(len(H)):
                print("    {", end='')
                L = []
                for c in range(len(H[r])):
                    L.append(float(H[r][c]))
                print(",".join(map(lambda x: str(x), L)) + ("}, //%d" % r))
            print("};")

        def output_vector(H, prefix='B0'):
            print(f"double {prefix}[{len(H)}] = {{")
            L = []
            for r in range(len(H)):
                L.append(float(H[r]))
            print(", ".join(map(lambda x: str(x), L)) + '};')

        for i in range(len(H)):
            output_matrix(H[i][0], f"M{i}e")
            output_vector(H[i][1], f"B{i}e")
        exit(1)

    ###
    # 6x - Inspired from Navigating the Deep: Signature Extraction on Deep Neural Networks - Peyrin et al.
    #      https://arxiv.org/pdf/2506.17047 - Table 1 & Table 6
    ###

    def create_static_instance_HL62(self):
        '''
        From: CIFAR10-3072-8(8)-1 (I) [ Eurocrypt 2026 ]
        Model: 3072x8^(8)x10 (Contractive)
        '''

        raise RuntimeError('Not implemented.')

    def create_static_instance_HL61(self):
        '''
        From: MNIST-784-16(8)-1 (III) [ Eurocrypt 2026 ]
        Model: 784x16^(8)x10 (Contractive)
        '''

        raise RuntimeError('Not implemented.')

    def create_static_instance_HL60(self):
        '''
        From MNIST-784-8(8)-1 (II) [ Eurocrypt 2026 ]
        Model: 784x8^(8)x10 (Contractive)
        '''

        raise RuntimeError('Not implemented.')

    ###
    # 5x - Ripped from publications
    ###

    def create_static_instance_HL52(self):
        '''
        8-deep DNN - LP coefficients - GeLU/None
        Model: 3072x256^(8)x10 (Contractive)
        '''
        self.model = DnnHP()
        MODELS_DIR = 'models/eurocrypt_2024'
        f = open(os.path.join(*[MODELS_DIR, 'cifar10_rgb_8x256.h5.pkl']),'rb')
        H = pickle.load(f)
        f.close()

        assert len(H) == 9
        H0 = H[0]
        H1 = H[1]
        H2 = H[2]
        H3 = H[3]
        H4 = H[4]
        H5 = H[5]
        H6 = H[6]
        H7 = H[7]
        Out = H[8]
        self.model.add_layer("hidden0", mp.matrix(H0[0]), mp.matrix(H0[1]), activation='gelu') # whatever
        self.model.add_layer("hidden1", mp.matrix(H1[0]), mp.matrix(H1[1]), activation='gelu') # whatever
        self.model.add_layer("hidden2", mp.matrix(H2[0]), mp.matrix(H2[1]), activation='gelu') # whatever
        self.model.add_layer("hidden3", mp.matrix(H3[0]), mp.matrix(H3[1]), activation='relu') # whatever
        self.model.add_layer("hidden4", mp.matrix(H4[0]), mp.matrix(H4[1]), activation='relu') # whatever
        self.model.add_layer("hidden5", mp.matrix(H5[0]), mp.matrix(H5[1]), activation='relu') # whatever
        self.model.add_layer("hidden6", mp.matrix(H6[0]), mp.matrix(H6[1]), activation='relu') # whatever
        self.model.add_layer("hidden7", mp.matrix(H7[0]), mp.matrix(H7[1]), activation='relu') # whatever
        self.model.add_layer("output", mp.matrix(Out[0]), mp.matrix(Out[1]), activation=None)

    def create_static_instance_HL51(self):
        '''
        3-deep DNN - LP coefficients - GeLU/None
        Model: 100x200^(3)x10 (Expansive)
        '''

        self.model = DnnHP()
        MODELS_DIR = 'models/eurocrypt_2024'
        f = open(os.path.join(*[MODELS_DIR, 'unitary_100_200x3_10.h5.pkl']),'rb')
        H = pickle.load(f)
        f.close()

        assert len(H) == 4
        H0 = H[0]
        H1 = H[1]
        H2 = H[2]
        Out = H[3]

        self.model.add_layer("hidden0", mp.matrix(H0[0]), mp.matrix(H0[1]), activation='gelu') # whatever
        self.model.add_layer("hidden1", mp.matrix(H1[0]), mp.matrix(H1[1]), activation='gelu') # whatever
        self.model.add_layer("hidden2", mp.matrix(H2[0]), mp.matrix(H2[1]), activation='gelu') # whatever
        self.model.add_layer("output", mp.matrix(Out[0]), mp.matrix(Out[1]), activation=None)

    def create_static_instance_HL50(self):
        '''
        1-deep DNN - LP coefficients - GeLU/None
        Model: 784x128x1 (Contractive)
        '''
        self.model = DnnHP()

        MODELS_DIR = 'models/eurocrypt_2024'
        f = open(os.path.join(*[MODELS_DIR, 'unitary_784_128_1.h5.pkl']),'rb')
        H = pickle.load(f)
        f.close()

        assert len(H) == 2
        H0 = H[0]
        Out = H[1]

        self.model.add_layer("hidden0", mp.matrix(H0[0]), mp.matrix(H0[1]), activation='gelu') # whatever
        self.model.add_layer("output", mp.matrix(Out[0]), mp.matrix(Out[1]), activation=None)

    ###
    # 3x - small Expansive DNN trained using DB/pima-indians-diabetes.data.csv
    ###

    def create_static_instance_HL31(self): # Never tested
        '''
        3-deep DNN - LP coefficients - GeLU/None
        Model: 6x7^3x1 (Expansive)
        '''
        self.model = DnnHP()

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

        H0 = [ [["-0.364514285576133", "-0.016550458973491", "0.834266133841140", "0.867612113669555", "0.497876222237116", "-1.201725170443270", "1.066178505265241"],
                ["-0.307574058030055", "0.724350450320765", "0.223931686010852", "-0.560485165096693", "-0.458378719777402", "-0.394325772350834", "0.162814505729954"],
                ["-0.331832174212157", "-0.329012517195424", "-0.109004591067752", "0.281091585236011", "-0.306167199840848", "-0.059772694435371", "-0.086947985446461"],
                ["-0.346832214951634", "0.806125884151993", "-0.036262683041158", "0.418404847730622", "0.188036215163604", "-0.347419761431085", "-0.184780993993923"],
                ["-0.400404691968928", "0.209215800537994", "-0.752613754042693", "-0.540254785225311", "0.513778817823841", "0.588283614234877", "0.607607831347345"],
                ["-0.157682475059363", "0.832750996976652", "0.538920692029193", "0.595135380766223", "0.008229342616544", "-0.042178994281861", "0.459640879118886"]
               ],
               ["0.000000000000000", "-0.158587544238259", "-0.078305977405553", "-0.110179206074845", "-0.140897192738644", "0.145965074553752", "-0.133938739201195"]]

        H1 = [ [["-0.054955220153738", "0.261629972769894", "-0.397762826045691", "0.541096244872523", "0.053133736142442", "-0.594815544135782", "0.531324401264317"],
                ["-0.543386974054104", "0.134872337143828", "-0.354452325309520", "-0.341411694327846", "-0.429240087078344", "-0.457475372760193", "-0.313251199519143"],
                ["0.099153396830777", "0.627319009476402", "-0.189952435156466", "-0.052944924589454", "0.267520454026569", "0.049727866660824", "0.679804396123644"],
                ["-0.117287037985009", "0.193304901841733", "-0.425574522848031", "-0.572997606232877", "0.217838101820001", "-0.276178848639639", "0.252809430185002"],
                ["-0.200127284698410", "0.158467084442135", "0.554575532302857", "0.425471428862370", "-0.003569312263654", "0.234821599342832", "0.234912825793393"],
                ["-0.056971571145982", "-0.566014380110662", "0.005238577226929", "-0.068597265279489", "-0.606935173704176", "-0.105752584868401", "-0.196208424898131"],
                ["0.515462151035707", "0.338118541613264", "-0.101193860766804", "-0.418486830319384", "0.411733082312171", "-0.263812673150041", "-0.252164578599504"]
               ],
               ["0.119850993992151", "-0.140945515808598", "-0.145535006787700", "0.000000000000557", "-0.302840562741104", "-0.000000000000000", "-0.209149673095082"]]

        H2 = [ [["-0.038948992592797", "0.650274696391823", "-0.005244877361111", "0.360493633995527", "-0.246815259540481", "0.536814927664471", "0.323676740923352"],
                ["0.065770860698267", "-0.137513450960368", "-0.105274101209005", "-0.508214328230043", "-0.318216614404950", "0.265809069792996", "-0.403586677946718"],
                ["-0.065096126113734", "0.458993458096924", "-0.637321970898343", "0.127658217066018", "-0.075355239443502", "0.031734932241023", "-0.334294838573765"],
                ["0.204642480718207", "-0.487646126052444", "0.232851684976121", "-0.096139424238013", "-0.636889504351732", "0.627489257342427", "-0.226658432482379"],
                ["0.568323245118803", "-0.461342398077924", "0.488399386658826", "0.513161306690250", "0.005412105003523", "0.328563401157875", "-0.393751143073561"],
                ["0.465650938669671", "-0.465697852153614", "0.525967463572263", "0.313889804388744", "-0.125999788761769", "-0.049812187318096", "0.151397485583249"],
                ["0.384293388649192", "0.537046190396605", "-0.474347690597124", "0.092849485164492", "-0.590774748990580", "0.306207607757518", "0.093472714419788"]
               ],
               ["-0.160813058075468", "-0.035513152580514", "0.223060903783458", "0.010625291099394", "0.026436950193702", "-0.128526548633461", "-0.006351633615516"]]

        Out = [ [["0.866855740854879"],
                 ["-0.499437417770906"],
                 ["-1.142539794983069"],
                 ["-0.398056327548938"],
                 ["-0.925312502553456"],
                 ["-0.554573430427390"],
                 ["-0.450585057937956"]
                ],
                ["0.022856740261577"]]

        self.model.add_layer("hidden0", mp.matrix(H0[0]), mp.matrix(H0[1]), activation='gelu')
        self.model.add_layer("hidden1", mp.matrix(H1[0]), mp.matrix(H1[1]), activation='gelu')
        self.model.add_layer("hidden2", mp.matrix(H2[0]), mp.matrix(H2[1]), activation='relu')
        self.model.add_layer("output", mp.matrix(Out[0]), mp.matrix(Out[1]), activation=None)

    # Note: Former --instance 10 from eurocrypt.sh
    def create_static_instance_HL30(self):
        '''
        3-deep DNN - LP coefficients (Manually crafted) - GeLU/None
        Model: 2x4x3^2x1 (~Expansive, not super clear)
        '''
        self.model = DnnHP()

        # signature of H0:
        # ----------------
        # 1.051 / -0.28 = -3.75357142857142857143
        # -0.1172 / 0.277 = -0.4231046931407942
        # 0.192 / 0.923 = 0.20801733477789815818
        # 0.289 / 0.341 = 0.84750733137829912023

        # b: ~0.60714285714285714286, 3.57400722021660649819, 1.19176598049837486457, -0.32258064516129032258

        # X0,X1 -> 4 neurones
        H0  = [  [["-0.28", "0.277", "0.923", "-0.341"],
                  ["1.051", "-0.1172", "0.192", "-0.289"],
                 ],
                 ["-0.17", "0.09", "0.22", "0.11"]]

        # 4 neurones -> 3 neurones
        H1  = [  [["-0.30", "0.12", "-0.10"],
                  ["-0.10", "0.702", "-0.10"],
                  ["0.4", "-0.02", "-0.381"],
                  ["-0.8810", "0.7702", "-0.2810"]
                 ],
                 ["-1.11", "0.8", "0.122"]]

        # 3 neurones -> 3 neurones
        H2  = [  [["-0.13247", "0.312", "-0.2783110"],
                  ["-0.123", "0.9952", "-0.23110"],
                  ["-0.78", "0.34349052", "-0.1103434"]],
                 ["-11", "-0.8", "5.122"]]

        Out =  [  [["-7"], ["2"], ["-1.8"]],
                  ["1"]]

        self.model.add_layer("hidden0", mp.matrix(H0[0]), mp.matrix(H0[1]), activation='gelu') # whatever
        self.model.add_layer("hidden1", mp.matrix(H1[0]), mp.matrix(H1[1]), activation='relu')
        self.model.add_layer("hidden2", mp.matrix(H2[0]), mp.matrix(H2[1]), activation='relu')
        self.model.add_layer("output", mp.matrix(Out[0]), mp.matrix(Out[1]), activation=None)

    ###
    # 2x - small Contractive DNN trained using DB/pima-indians-diabetes.data.csv
    ###

    def create_static_instance_HL27(self):
        raise RuntimeError('Uninimplemented.')

    def create_static_instance_HL26(self):
        raise RuntimeError('Uninimplemented.')

    def create_static_instance_HL25(self):
        raise RuntimeError('Uninimplemented.')

    def create_static_instance_HL24(self):
        '''
        5-deep DNN - LP coefficients - GeLU/None
        Model: 6x6^5x4 (Contractive)
        '''
        self.model = DnnHP()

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

        H0  = [M0,B0]
        H1  = [M1,B1]
        H2  = [M2,B2]
        H3  = [M3,B3]
        H4  = [M4,B4]
        Out  = [M5,B5]

        self.model.add_layer("hidden0", mp.matrix(H0[0]), mp.matrix(H0[1]), activation='gelu') # whatever
        self.model.add_layer("hidden1", mp.matrix(H1[0]), mp.matrix(H1[1]), activation='gelu') # whatever
        self.model.add_layer("hidden2", mp.matrix(H2[0]), mp.matrix(H2[1]), activation='gelu') # whatever
        self.model.add_layer("hidden3", mp.matrix(H3[0]), mp.matrix(H3[1]), activation='relu') # whatever
        self.model.add_layer("hidden4", mp.matrix(H4[0]), mp.matrix(H4[1]), activation='relu') # whatever
        self.model.add_layer("output", mp.matrix(Out[0]), mp.matrix(Out[1]), activation=None)

    def create_static_instance_HL23(self): # Gelu
        '''
        3-deep DNN - LP coefficients - GeLU/None
        Model: 6x5^3x4 (Contractive)
        '''
        self.model = DnnHP()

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


        H0  = [ M0, B0 ]
        H1  = [ M1, B1 ]
        H2  = [ M2, B2 ]
        Out  = [ M3, B3 ]

        self.model = DnnHP()
        self.model.add_layer("hidden0", mp.matrix(H0[0]), mp.matrix(H0[1]), activation='gelu')
        self.model.add_layer("hidden1", mp.matrix(H1[0]), mp.matrix(H1[1]), activation='gelu')
        self.model.add_layer("hidden2", mp.matrix(H2[0]), mp.matrix(H2[1]), activation='relu')
        self.model.add_layer("output", mp.matrix(Out[0]), mp.matrix(Out[1]), activation=None)

    def create_static_instance_HL22(self): # Gelu
        '''
        4-deep DNN - LP coefficients - GeLU/None
        Model: 4x4^4x4 (Contractive)
        '''
        self.model = DnnHP()

        # signature of H0:
        # ----------------
        # 0.46291948616725775
        # -0.008241194849346708
        # 0.9470981001393943
        # 5.22935129800668

        # signature of H1:
        # ----------------
        # -1.7700496761656346
        # -1.2438115507803926
        # 0.9683577220759215
        # 0.9235632264168091

        # signature of H3:
        # ----------------
        # 0.2025524932040571
        # -0.3461637342257604
        # 0.5051150546288926
        # -0.9207053871192209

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

        H0  = [ M0, B0 ]
        H1  = [ M1, B1 ]
        H2  = [ M2, B2 ]
        H3  = [ M3, B3 ]
        Out  = [ M4, B4 ]

        self.model = DnnHP()
        self.model.add_layer("hidden0", mp.matrix(H0[0]), mp.matrix(H0[1]), activation='gelu')
        self.model.add_layer("hidden1", mp.matrix(H1[0]), mp.matrix(H1[1]), activation='gelu')
        self.model.add_layer("hidden2", mp.matrix(H2[0]), mp.matrix(H2[1]), activation='relu')
        self.model.add_layer("hidden3", mp.matrix(H3[0]), mp.matrix(H3[1]), activation='relu')
        self.model.add_layer("output", mp.matrix(Out[0]), mp.matrix(Out[1]), activation=None)

    ###
    # 0-10 - extra small Contractive DNN trained using DB/pima-indians-diabetes.data.csv
    ###

    def create_static_instance_HL4(self):
        '''
        3-deep DNN - LP coefficients - ReLu
        Model: 2x3^3x1 (Expansive)
        '''
        self.model = DnnHP()

        H0  = [ [["0.349166101292525", "-0.938298320583159", "-0.316564192031427"],
                 ["0.633286200433273", "-0.320294211622542", "-0.378458572851250"]],
                ["0.057113399718064", "0.101767586414505", "-0.107540252070776"]]

        H1 = [ [["-0.022215929427528", "0.832061518669894", "0.159802765236151"],
                ["-0.661532115753156", "0.780638290595201", "-0.920725817126226"],
                ["-0.303884232979076", "0.687403727288290", "-0.170568453206216"]],
               ["-0.005507841825771", "0.041096781352313", "-0.014440586873217"]]

        H2 = [ [["-0.184388361337235", "-0.492754901374450", "0.551900030097840"],
                ["0.709233887635220", "0.413756237118660", "0.891241111847707"],
                ["0.592802278329021", "0.365404709964763", "-0.290770379627101"]],
               ["0.002033473634300", "-0.006808445402090", "0.007779208957721"]]

        Out =  [ [["0.147314533464864"],
                  ["-0.536421592824882"],
                  ["1.184072524996662"]],
                 ["-0.030493245429150"] ]

        self.model.add_layer("hidden0", mp.matrix(H0[0]), mp.matrix(H0[1]), activation='relu')
        self.model.add_layer("hidden1", mp.matrix(H1[0]), mp.matrix(H1[1]), activation='relu')
        self.model.add_layer("hidden2", mp.matrix(H2[0]), mp.matrix(H2[1]), activation='relu')
        self.model.add_layer("output", mp.matrix(Out[0]), mp.matrix(Out[1]), activation=None)

    def create_static_instance_HL3(self):
        '''
        2-deep DNN - LP coefficients - ReLU
        Model: 2x3^2x2 (Expansive)
        '''

        self.model = DnnHP()

        H0  = [ [[ "1.1010447", "-0.77213562", "0.76090456" ],
                 [ "0.48287688", "1.09057424", "0.48179478" ]],
                [ "0.11460839", "0.20485735", "-0.19398336" ],
              ]

        H1  = [ [[ "-0.66551108", "0.53057013", "0.64260218" ],
                 [ "-0.12561251", "-0.6368745", "-0.98412715" ],
                 [ "0.85484781", "0.37443994", "-0.33680277" ]],
                [ "-0.19365128", "-0.20983963", "-0.25256711"]
              ]

        Out = [ [[ "-0.77250916", "0.27947651" ],
                 [ "0.15880319", "-0.23918633" ],
                 [ "0.55958872", "-0.72604788" ]],
                [ "-0.292759", "-0.22770089" ]
              ]

        self.model.add_layer("hidden0", mp.matrix(H0[0]), mp.matrix(H0[1]), activation='relu')
        self.model.add_layer("hidden1", mp.matrix(H1[0]), mp.matrix(H1[1]), activation='relu')
        self.model.add_layer("output", mp.matrix(Out[0]), mp.matrix(Out[1]), activation=None)

    def create_static_instance_HL2(self):
        '''
        1-deep DNN - LP coefficients - ReLU
        Model: 2x3x1 (Expansive)
        '''
        self.model = DnnHP()

        H0  = [ [["0.180572094094854", "1.019879458313560", "0.339306166606839"],
                 ["-0.060868169175118", "-0.542831478074713", "-0.794461656569700"]],
                ["-0.070260445153381", "-0.000000000000000", "0.000000000000000"]]

        Out = [ [["-0.802109410370502"],
                 ["-0.982584205461994"],
                 ["0.592751602773239"]],
                ["0.347727653011838"]]

        self.model.add_layer("hidden0", mp.matrix(H0[0]), mp.matrix(H0[1]), activation='relu')
        self.model.add_layer("output", mp.matrix(Out[0]), mp.matrix(Out[1]), activation=None)

    def create_static_instance_HL1(self):
        '''
        1-deep DNN - LP coefficients - ReLU
        Model: 2x3x2 (Expansive)
        '''
        self.model = DnnHP()

        H0  = [ [["-0.18390995", "0.32111955", "-0.22702459"],
                 ["-0.2988178", "0.62676257", "0.87296104"]],
                 ["0.0", "0.02070264", "-0.02640095"] ]
        Out = [ [["0.34697866", "0.63652813"],
                 ["0.7813421", "-0.5067726"],
                 ["0.36839473", "0.34597632"]],
                ["-0.26979113", "-0.02600425"] ]

        self.model.add_layer("hidden0", mp.matrix(H0[0]), mp.matrix(H0[1]), activation='relu')
        self.model.add_layer("output", mp.matrix(Out[0]), mp.matrix(Out[1]))

    def create_static_instance_HL0(self):
        '''
        1-deep DNN - LP coefficients (manually crafted) - ReLU
        Model: 2x2x1 (Contractive)
        '''
        self.model = DnnHP()

        H0  = [  [["-0.28", "-0.1"],
                  ["1.051", "-0.2"]],
                  ["-0.17", "1"]]

        Out =  [  [["-9"], ["0"] ],
                   ["1"]]

        self.model.add_layer("hidden0", mp.matrix(H0[0]), mp.matrix(H0[1]), activation='relu')
        self.model.add_layer("output", mp.matrix(Out[0]), mp.matrix(Out[1]), activation=None)

    ###
    # DNN - API
    ###

    def F(self, X):
        '''
        Returns the output of the neuron network.
        '''

        # Measures the number of DNN calls.
        stats.data_complexity += 1
        assert self.model
        Y = self.model.F(X)
        return DnnPointHp(self, [Y[0]])

    def get_nr_layers(self):
        return self.model.get_nr_layers()

    def get_layer(self, idx):
        """
        Return the idx layer object.
        """
        return self.model.get_layer(idx)

    def get_input_dimension(self):
        """
        Return the dimension of the last layer,
        therefore the output dimension of the DNN.
        """
        first = self.get_layer(0)
        return first.M.rows

    def get_output_dimension(self):
        """
        Return the dimension of the last layer,
        therefore the output dimension of the DNN.
        """
        last = self.get_layer(-1)
        return len(last.B)

    def get_activation_function(self, i, as_str=False):
        """
        Return the activation function of a specific layer or the
        name of the function if as_str is True.
        """
        layer = self.get_layer(i)
        return layer.get_activation_function(as_str=as_str)

    def set_activation_function(self, i, activation):
        """
        Sets/changes the activation function of a specific layer i (by name).
        """
        layer = self.get_layer(i)
        return layer.set_activation_function(activation)

    def get_layer_i_dimension(self, i):
        """
        Return the dimension of the layer i.
        """
        layer = self.get_layer(i)
        return layer.M.rows

    def get_nr_neurons(self, layer_id):
        '''
        Provides the number of neurons for a given layer.
        '''
        requested_layer = self.get_layer(layer_id)
        if not requested_layer:
            return None
        Hi,Bi = requested_layer.get_weights()
        return len(Bi)

    def get_neuron(self, layer_id, neuron_id):
        '''
        Returns the requested neurons ni at layer j.
        '''
        requested_layer = self.get_layer(layer_id)
        if not requested_layer:
            return None
        Hi,Bi = requested_layer.get_weights()
        return list(Hi.column(neuron_id)), Bi[neuron_id]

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
            nis.append([list(Hi.column(neuron_id)), Bi[neuron_id]])
        return nis

    def get_signatures(self, layer_id, no_bj=False):
        '''
        Returns the signatures for a given layer (layer_id).
        This is going to be useful as a comparison with the signatures
        that we are generating.
        ''' # TODO: singleton design pattern.
        requested_layer = self.get_layer(layer_id)
        if not requested_layer:
            return None
        Hi,Bi = requested_layer.get_weights()
        nr_neurons = len(Bi)
        sigs = []
        for i in range(nr_neurons):
            sig = [ 1 ]
            HiList = list(Hi.column(i))
            for j in range(1, len(HiList)):
                sig.append(HiList[j]/HiList[0])
            if no_bj:
                sigs.append(sig)
            else:
                sigs.append((sig, Bi[i]/HiList[0]))
        return sigs

    def __get_neurons_output(self, Xi, L, with_nonlinearity=False):
        return L(Xi, with_nonlinearity=with_nonlinearity)

    def __get_neuron_output(self, Xi, L, ni, with_nonlinearity=False):
        return self.__get_neurons_output(Xi, L, with_nonlinearity=with_nonlinearity)[ni]

    def get_neuron_output(self, Xi, li, ni, with_nonlinearity=False):
        L = self.get_layer(li)
        return self.__get_neuron_output(Xi, L, ni, with_nonlinearity=with_nonlinearity)

    def get_neurons_output(self, Xi, li, with_nonlinearity=False):
        L = self.get_layer(li)
        return self.__get_neurons_output(Xi, L, with_nonlinearity=with_nonlinearity)

    def is_neuron_active_at_Xi(self, layer_id, neuron_id, Xi):
        r = self.get_neuron_output(Xi, layer_id, neuron_id, with_nonlinearity=True)
        if r > 0:
            return True, r
        else:
            return False, r

    def is_neuron_active_at_Xi2(self, layer_id, neuron_id, Xi, threshold=2.5):
        r = self.get_neuron_output(Xi, layer_id, neuron_id, with_nonlinearity=True)
        if np.abs(r) > threshold:
            return True, r
        else:
            return False, r

    def get_neuron_state_around_Xi(self, Xi, li, ni): ### BROKEN
        '''
        Returns the state (NL,L,0) of a neuron (layer:li,neuron_idx:ni)
        for input Xi.
        Note: This is completely empirical but works decently well as it
        is for instance 10 & 11.
        '''

        # 2 empirical parameters
        h = 2
        threshold = 1e-4

        L = self.get_layer(li)

        def apply_F2(Xi,ni):
            return L(Xi)[ni]

        Ei = self.get_Ei(0, len(Xi))
        X0 = Xi
        X1 = Xi+1*h*Ei
        X2 = Xi+2*h*Ei
        Y0 = apply_F2(X0,ni)
        Y1 = apply_F2(X1,ni)
        Y2 = apply_F2(X2,ni)

        if mp.fabs(Y0) < threshold and mp.fabs(Y1) < threshold and mp.fabs(Y2) < threshold:
            return '0'

        dY1 = (Y1-Y0)/h
        dY2 = (Y2-Y1)/h
        print("Y0,Y1,Y2", Y0, Y1, Y2)
        print("dY1/dY2", dY1, dY2, (dY2-dY1)/h)
        # ~ if(mp.fabs((dY2-dY1)/h) < threshold):

        if dY1 == dY2:
            return 'L'
        else:
            return 'NL'

    def get_distance_point_to_hyperplan(self, Xi, H):

        assert len(H) == 2
        A,b = H
        assert len(A) == len(Xi)

        num = sum(A[i]*Xi[i] for i in range(len(Xi)))
        num += b
        num = np.abs(num)
        if isinstance(A, list):
            denom = self.point_from_list(A).norm()
        else:
            denom = A.norm()
        return num/denom

    def get_random_point_of_hyperplan(self, signature, boundary=2048):
        '''
        Being given an hyperplan (Sijk,bij) computes P such as
        P belongs to the hyperplan and P has coefficients in [0,boundary]
        '''
        mij, bj = signature
        P = [ boundary*np.random.ranf() for i in range(len(mij)-1) ]
        s=0
        for i in range(len(P)):
            s+= P[i]*mij[i]
        P.append((-bj-s)/mij[-1])
        assert len(P) == len(mij)
        Xi = self.point_from_list(P)
        return Xi

    def is_in_NL_zone(self, Xi, threshold=1e-7):
        '''
        Returns True if the point is in the NL zone of a specific neuron,
        else otherwise.
        '''
        epsilon = 1e-7
        input_dimension = self.get_input_dimension()
        Ei = [ self.create_point(list(epsilon*self.get_Ei(i, input_dimension))) for i in range(input_dimension) ]
        df1_x0, df2_x0, df3_x0, _ = self.compute_differentials_order_1234(Xi, Ei[0]) # TODO: degager la derivee 4eme

        for i in range(input_dimension-1):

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
        return self.create_point(list(Xi + distance*EpsVect))

    def get_random_point_next_to_hyperplan(self, signature, boundary=2048, distance=1, check_NL=False, check_NL_boundary=1e-7):
        '''
        Creates a point close to the hyperplan.
        This is mostly for simulating some approximate result.
        '''

        while 1:
            Xi = self.__get_random_point_next_to_hyperplan(signature, boundary=boundary, distance=distance)
            if not check_NL:
                return Xi

            ret, delta = self.is_in_NL_zone(Xi, threshold=check_NL_boundary)
            if not ret:
                continue

            return Xi

    ###
    # Points
    ###

    def point_from_list(self, L):
        return DnnPointHp(self, [list(L)])

    ###
    # Floats
    ###

    def sqrt(self, x):
        if x < 0:
            return mp.mpf(0.0)
        return mp.sqrt(x)

    def cbrt(self, x):
        if x < 0:
            return -mp.cbrt(mp.fabs(x))
        else:
            return mp.cbrt(x)
###
# Points
###

class DnnPointHp(mp.matrix):

    def __init__(self, dnnobj: DnnAttackHp, *args):
        assert len(args) == 1
        if isinstance(args[0], list):
            pass
        elif isinstance(args[0], np.ndarray):
            pass
        else:
            raise RuntimeError(f"[!] DnnPointHp is created from object of type: {type(args[0])}")

        super().__init__(*args)
        self.dnnobj = dnnobj

    def __str__(self):
        return f'[Point] {len(self)}'

    def norm(self):
        return mp.norm(self)

    def matmult(self, M):
        Mrot = mp.matrix(M).T
        return self.dnnobj.point_from_list(list(self*Mrot))
