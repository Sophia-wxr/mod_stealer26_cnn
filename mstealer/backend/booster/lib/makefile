CC = gcc
CFLAGS = -Wall -Wextra -lm -fanalyzer -lm
GSL_CFLAGS = $(shell pkg-config --cflags gsl 2>/dev/null)

default: libbooster.a

libbooster.a: dnn.o rand.o instance1.o instance22.o instance23.o instance24.o instance25.o instance26.o instance27.o instance30.o instance31.o instance50.o instance51.o instance52.o instance60.o instance61.o instance62.o
	ar rcs $@ $^
    
dnn.o: source/dnn.c source/dnn.h
	$(CC) -c $< -fPIC $(CFLAGS) $(GSL_CFLAGS) -O2 -march=native -fexcess-precision=standard -ffp-contract=off -fno-fast-math

instance1.o: source/instance1.c
	$(CC) -c $< -fPIC $(CFLAGS)

instance22.o: source/instance22.c
	$(CC) -c $< -fPIC $(CFLAGS)

instance23.o: source/instance23.c
	$(CC) -c $< -fPIC $(CFLAGS)

instance24.o: source/instance24.c
	$(CC) -c $< -fPIC $(CFLAGS)

instance25.o: source/instance25.c
	$(CC) -c $< -fPIC $(CFLAGS)

instance26.o: source/instance26.c
	$(CC) -c $< -fPIC $(CFLAGS)

instance27.o: source/instance27.c
	$(CC) -c $< -fPIC $(CFLAGS)

instance30.o: source/instance30.c
	$(CC) -c $< -fPIC $(CFLAGS)

instance31.o: source/instance31.c
	$(CC) -c $< -fPIC $(CFLAGS)

instance50.o: source/instance50.c
	$(CC) -c $< -fPIC $(CFLAGS)

instance51.o: source/instance51.c
	$(CC) -c $< -fPIC $(CFLAGS)

instance52.o: source/instance52.c
	$(CC) -c $< -fPIC $(CFLAGS)

instance60.o: source/instance60.c
	$(CC) -c $< -fPIC $(CFLAGS)

instance61.o: source/instance61.c
	$(CC) -c $< -fPIC $(CFLAGS)

instance62.o: source/instance62.c
	$(CC) -c $< -fPIC $(CFLAGS)

rand.o: source/rand.c
	$(CC) -c $< -fPIC $(CFLAGS)

clean:
	rm -f *.o *.a
