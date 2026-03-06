LIB_DIR = lib

default: booster

booster: setup.py booster.pyx $(LIB_DIR)/libbooster.a
	python3 setup.py build_ext --inplace && rm -Rf build && rm booster.c

$(LIB_DIR)/libbooster.a:
	make -C $(LIB_DIR) libbooster.a

clean:
	rm *.so
