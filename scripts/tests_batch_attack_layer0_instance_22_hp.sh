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
        --22)
        NID=22
        shift
        ;;
        --23)
        NID=23
        shift
        ;;
        --24)
        NID=24
        shift
        ;;
    *)
        # Option inconnue ou argument positionnel
        shift
        ;;
    esac
done

echo "******** TARGET: instance $NID ****************"
if [ $CHEAT_MODE -eq 1 ];
    then echo "******** CHEATING ENABLED ****************"
fi

echo "time python model_stealer.py --attack --layer 0 --instance 22 --hp --bound 128 --iterations 128 --seed 1 --color --skip-bj --skip-a0 $PARAM" 
time python model_stealer.py --attack --layer 0 --instance $NID --hp --bound 128 --iterations 128 --seed 1 --color --skip-bj --skip-a0 $PARAM  # 0m29.412s
echo "time python model_stealer.py --attack --layer 0 --instance 22 --hp --bound 128 --iterations 128 --seed 2 --color --skip-bj --skip-a0 $PARAM"
time python model_stealer.py --attack --layer 0 --instance $NID --hp --bound 128 --iterations 128 --seed 2 --color --skip-bj --skip-a0 $PARAM   # 0m29.766s
echo "time python model_stealer.py --attack --layer 0 --instance 22 --hp --bound 128 --iterations 128 --seed 3 --color --skip-bj --skip-a0 $PARAM"
time python model_stealer.py --attack --layer 0 --instance $NID --hp --bound 128 --iterations 128 --seed 3 --color --skip-bj --skip-a0 $PARAM   # 0m36.043s
echo "time python model_stealer.py --attack --layer 0 --instance 22 --hp --bound 128 --iterations 128 --seed 4 --color --skip-bj --skip-a0 $PARAM"
time python model_stealer.py --attack --layer 0 --instance $NID --hp --bound 128 --iterations 128 --seed 4 --color --skip-bj --skip-a0 $PARAM   # 0m29.219s
echo "time python model_stealer.py --attack --layer 0 --instance 22 --hp --bound 128 --iterations 128 --seed 20 --color --skip-bj --skip-a0 $PARAM"
time python model_stealer.py --attack --layer 0 --instance $NID --hp --bound 128 --iterations 128 --seed 20 --color --skip-bj --skip-a0 $PARAM  # 0m20.940s
echo "time python model_stealer.py --attack --layer 0 --instance 22 --hp --bound 128 --iterations 1024 --seed 20 --color --skip-bj --skip-a0 $PARAM"
time python model_stealer.py --attack --layer 0 --instance $NID --hp --bound 128 --iterations 512 --seed 20 --color --skip-bj --skip-a0 $PARAM # 0m57.810s
echo "time python model_stealer.py --attack --layer 0 --instance 22 --hp --bound 128 --iterations 128 --seed 21 --color --skip-bj --skip-a0 $PARAM"
time python model_stealer.py --attack --layer 0 --instance $NID --hp --bound 128 --iterations 128 --seed 21 --color --skip-bj --skip-a0 $PARAM  # 0m30.920s
echo "time python model_stealer.py --attack --layer 0 --instance 22 --hp --bound 128 --iterations 512 --seed 21 --color --skip-bj --skip-a0 $PARAM"
time python model_stealer.py --attack --layer 0 --instance $NID --hp --bound 128 --iterations 512 --seed 21 --color --skip-bj --skip-a0 $PARAM  # 0m47.615s
echo "time python model_stealer.py --attack --layer 0 --instance 22 --hp --bound 128 --iterations 128 --seed 22 --color --skip-bj --skip-a0 $PARAM"
time python model_stealer.py --attack --layer 0 --instance $NID --hp --bound 128 --iterations 128 --seed 22 --color --skip-bj --skip-a0 $PARAM  # 2m15.560s
echo "time python model_stealer.py --attack --layer 0 --instance 22 --hp --bound 128 --iterations 128 --seed 23 --color --skip-bj --skip-a0 $PARAM"
time python model_stealer.py --attack --layer 0 --instance $NID --hp --bound 128 --iterations 128 --seed 23 --color --skip-bj --skip-a0 $PARAM  # 0m21.761s
echo "time python model_stealer.py --attack --layer 0 --instance 22 --hp --bound 128 --iterations 128 --seed 24 --color --skip-bj --skip-a0 $PARAM"
time python model_stealer.py --attack --layer 0 --instance $NID --hp --bound 128 --iterations 128 --seed 24 --color --skip-bj --skip-a0 $PARAM # 0m15.737s
