all:
	gcc -c display.c -Wall -Wextra -O2 -fanalyzer -lm
	gcc -c dnn.c -fPIC -Wall -Wextra -O2 -fanalyzer -lm
	gcc -c rand.c -fPIC -Wall -Wextra -O2 -fanalyzer -lm
	gcc dnn.o rand.o display.o -o libdnn.so -shared -fPIC -Wextra -O2 -fanalyzer -lm
	gcc test_dnn.c rand.o dnn.o display.o -o test_dnn -lgsl -lm -Wall -Wextra -O2 -fanalyzer -lm

clean:
	rm -f *.o
