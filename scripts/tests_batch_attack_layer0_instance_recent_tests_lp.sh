#!/bin/sh

CHEAT_MODE=0
PARAM=""

# 2. Analyse des arguments de la ligne de commande
while [[ $# -gt 0 ]]; do

    case $1 in
        --cheat)
        # On assigne une valeur (par exemple "true" ou "1") si l'option est présente
        CHEAT_MODE=1
        PARAM="${PARAM}${PARAM:+ }$1"
        shift # On passe à l'argument suivant
        ;;
        --stats)
        PARAM="${PARAM}${PARAM:+ }$1"
        shift
        ;;
        --turbo)
        PARAM="${PARAM}${PARAM:+ }$1"
        shift
        ;;
    *)
        # Option inconnue ou argument positionnel
        shift
        ;;
    esac
done

if [ $CHEAT_MODE -eq 1 ];
    then echo "******** CHEATING ENABLED ****************"
fi

###
# MNIST-784-8(8)-1 (II)
###

# No turbo
python model_stealer.py --color --attack --layer 0 --instance 60 --iterations 512 --bound 128 --af gelu $PARAM --seed 1 --skip-a0              # 132.54s (no turbo): 8/8
python model_stealer.py --color --attack --layer 0 --instance 60 --iterations 512 --bound 128 --af gelu,gelu $PARAM --seed 1 --skip-a0         # 129.28s (no turbo): 8/8
python model_stealer.py --color --attack --layer 0 --instance 60 --iterations 512 --bound 128 --af gelu,gelu,mish $PARAM --seed 2 --skip-a0    # 383s (no turbo): 8/8
python model_stealer.py --color --attack --layer 0 --instance 60 --iterations 512 --bound 128 --af silu,gelu $PARAM --seed 2 --skip-a0         # 201.12s (no turbo): 8/8
python model_stealer.py --color --attack --layer 0 --instance 60 --iterations 512 --bound 128 --af gelu $PARAM --seed 1337 --skip-a0           # 90.80s (no turbo)
python model_stealer.py --color --attack --layer 0 --instance 60 --iterations 512 --bound 128 --af gelu,gelu $PARAM --seed 1337 --skip-a0      # 78.98s (no turbo)
python model_stealer.py --color --attack --layer 0 --instance 60 --iterations 512 --bound 128 --af gelu,gelu,mish $PARAM --seed 1337 --skip-a0 # 166.99s (no turbo)
python model_stealer.py --color --attack --layer 0 --instance 60 --iterations 512 --bound 128 --af selu,gelu $PARAM --seed 1337 --skip-a0      # 141s (no turbo)
python model_stealer.py --color --attack --layer 0 --instance 60 --iterations 512 --bound 128 --af silu,gelu $PARAM --seed 1337 --skip-a0      # 93.83s (no turbo)

###
# MNIST-784-16(8)-1 (III)
###

# No turbo: Too long because of sig^0_6, 15/16 fetched in a few min then hangs for ever. We can have stats using a trick or by changing the curve.
#~ python model_stealer.py --color --attack --layer 0 --instance 61 --iterations 512 --bound 128 --af gelu --seed 1337 --skip-a0 $PARAM
#~ python model_stealer.py --color --attack --layer 0 --instance 61 --iterations 512 --bound 128 --af gelu --seed 1338 --skip-a0 $PARAM
#~ python model_stealer.py --color --attack --layer 0 --instance 61 --iterations 512 --bound 128 --af gelu --seed 1339 --skip-a0 $PARAM

# With turbo: very very fast but bug!
python model_stealer.py --color --attack --layer 0 --instance 61 --iterations 512 --bound 128 --af gelu --cheat --stats --seed 1337 --skip-a0 --turbo $PARAM # 32.56s 11/16
python model_stealer.py --color --attack --layer 0 --instance 61 --iterations 512 --bound 128 --af gelu --cheat --stats --seed 1338 --skip-a0 --turbo $PARAM # 76.59s 13/16
python model_stealer.py --color --attack --layer 0 --instance 61 --iterations 512 --bound 128 --af gelu --cheat --stats --seed 1339 --skip-a0 --turbo $PARAM # 67.86s 11/16

###
# CIFAR10-3072-8(8)-1 (I)
###

# With turbo: very very fast but bug!
python model_stealer.py --color --attack --layer 0 --instance 62 --iterations 512 --bound 128 --af gelu --seed 1338 --skip-a0 --turbo $PARAM # 168.80s avec 6/8 (collision), Missing: [3, 6]
python model_stealer.py --color --attack --layer 0 --instance 62 --iterations 512 --bound 128 --af gelu --seed 1339 --skip-a0 --turbo $PARAM # 216.21s avec 6/8 (collision), Missing: [3, 4]
python model_stealer.py --color --attack --layer 0 --instance 62 --iterations 512 --bound 128 --af gelu --seed 1340 --skip-a0 --turbo $PARAM # 193.43s avec 6/8 (collision), Missing: [0, 3]
python model_stealer.py --color --attack --layer 0 --instance 62 --iterations 512 --bound 128 --af gelu --seed 1341 --skip-a0 --turbo $PARAM # 214.93s avec 4/8
python model_stealer.py --color --attack --layer 0 --instance 62 --iterations 512 --bound 128 --af gelu --seed 1342 --skip-a0 --turbo $PARAM # 185.78s avec 6/8 (collision), Missing: [0, 3]
python model_stealer.py --color --attack --layer 0 --instance 62 --iterations 512 --bound 128 --af gelu --seed 1343 --skip-a0 --turbo $PARAM # 167.91s avec 5/8 (collision), Missing: [3, 6, 7]

# No turbo:
#~ python model_stealer.py --color --attack --layer 0 --instance 62 --iterations 512 --bound 128 --af gelu --cheat --stats --seed 1338 --skip-a0 $PARAM # interrompu au bout de quelques minutes car le dernier neurone est incorrectement dans la blacklist, tout le reste est ok.
