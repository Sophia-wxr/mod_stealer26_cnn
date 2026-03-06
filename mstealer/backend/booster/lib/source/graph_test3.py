#!/usr/bin/env python

import sys
import re
import matplotlib.pyplot as plt
import numpy as np

def plot(fname, fa_name):

    try:
        f = open(fname)
        lines = f.readlines()
        f.close()
    except Exception as e:
        print("[!] Cannot open file...", e)
        sys.exit(-2)

    try:
        records = []
        for i, line in enumerate(lines):
            if i == 0:
                continue
            L = re.findall(':[0-9.e-]+[,\n]', line)
            assert len(L) == 7
            L2 = list(map(lambda x: x[1:-1], L))
            instance = int(L2[0])
            samples = int(L2[1])
            alpha = float(L2[2])
            seed = int(L2[3])
            boundary = int(L2[4])
            nr_neurons = int(L2[6])
            record = (instance, samples, alpha, seed, boundary, 0, nr_neurons)
            records.append(record)

        instances = set(map(lambda x: x[0], records))
        alphas = set(map(lambda x: x[2], records))
        seeds = set(map(lambda x: x[3], records))
        boundaries = set(map(lambda x: x[4], records))

        labels = [ chr(i) for i in range(len(boundaries)) ]
        current_instance = 22
        colors=['bo--', 'go--']

        fig, axs = plt.subplots(2, len(instances))
        for j, current_instance in enumerate(sorted(instances)):
            for i, current_alpha in enumerate(alphas):
                d = {}
                for record in records:
                    if record[0] != current_instance:
                        continue
                    if record[2] != current_alpha:
                        continue

                    boundary = record[4]
                    if boundary not in d.keys():
                        d[boundary] = []
                    d[boundary].append(record[6]/record[1])

                X = list(map(int, d.keys()))[:-1]
                Y = list(map(lambda x: np.mean(d[x]), d))[:-1]
                # ~ print(d)
                # ~ print(X)
                # ~ print(Y)
                axs[i,j].plot(X,Y, colors[i])
                axs[i,j].set_title(f'af:{fa_name}\ninstance:{current_instance}, alpha:{current_alpha}')

        plt.show()
    except Exception as e:
        print("[!] Unexpected error!", e)
        sys.exit(-3)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("[!] file argument please... [fname] [activation_function_name]")
        sys.exit(-1)
    plot(sys.argv[1], sys.argv[2])
