#!/bin/sh

CHEAT_MODE=0
PARAM=""
NID=22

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
        --debug-siever)
        PARAM="${PARAM}${PARAM:+ }"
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

time unbuffer python model_stealer.py --attack --layer 1 --instance 24 --bound 128 --iterations 64 --seed 1 --color --af gelu,gelu,gelu,relu --peeloff $PARAM
time unbuffer python model_stealer.py --attack --layer 2 --instance 24 --bound 128 --iterations 64 --seed 1 --color --af gelu,gelu,gelu,relu --peeloff $PARAM
time unbuffer python model_stealer.py --attack --layer 1 --instance 24 --bound 128 --iterations 64 --seed 1337 --color --af gelu,mish,relu,relu --peeloff $PARAM
time unbuffer python model_stealer.py --attack --layer 1 --instance 24 --bound 128 --iterations 64 --seed 1337 --color --af gelu,gelu,relu,relu --peeloff $PARAM
time unbuffer python model_stealer.py --attack --layer 1 --instance 24 --bound 128 --iterations 64 --seed 1337 --color --af gelu,gelu,gelu,relu --peeloff $PARAM
time unbuffer python model_stealer.py --attack --layer 1 --instance 24 --bound 128 --iterations 64 --seed 1337 --color --af silu,silu,relu,relu --peeloff $PARAM
time unbuffer python model_stealer.py --attack --layer 1 --instance 24 --bound 128 --iterations 64 --seed 1337 --color --af silu,sigmoid,relu,relu --peeloff $PARAM
time unbuffer python model_stealer.py --attack --layer 1 --instance 24 --bound 128 --iterations 64 --seed 1337 --color --af gelu,sigmoid,relu,relu --peeloff $PARAM
time unbuffer python model_stealer.py --attack --layer 1 --instance 24 --bound 128 --iterations 64 --seed 1337 --color --af relu,sigmoid,relu,relu --peeloff $PARAM
time unbuffer python model_stealer.py --attack --layer 1 --instance 24 --bound 128 --iterations 64 --seed 1337 --color --af relu,selu,relu,relu --peeloff $PARAM
time unbuffer python model_stealer.py --attack --layer 2 --instance 24 --bound 128 --iterations 64 --seed 1337 --color --af gelu,gelu,gelu,relu --peeloff $PARAM
time unbuffer python model_stealer.py --attack --layer 2 --instance 24 --bound 128 --iterations 64 --seed 1337 --color --af gelu,gelu,sigmoid,relu --peeloff $PARAM
time unbuffer python model_stealer.py --attack --layer 2 --instance 24 --bound 128 --iterations 64 --seed 1337 --color --af relu,silu,silu,relu --peeloff $PARAM
time unbuffer python model_stealer.py --attack --layer 3 --instance 24 --bound 128 --iterations 64 --seed 1337 --color --af gelu,gelu,gelu,gelu --peeloff $PARAM
# BUG:
time unbuffer python model_stealer.py --attack --layer 1 --instance 23 --bound 128 --iterations 64 --seed 1337 --color --af gelu,mish,relu,relu --peeloff $PARAM
time unbuffer python model_stealer.py --attack --layer 1 --instance 31 --bound 128 --iterations 64 --seed 1337 --color --af gelu,mish,relu,relu --peeloff $PARAM
