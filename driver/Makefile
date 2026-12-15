# Build:  make KDIR=/lib/modules/$(uname -r)/build      (default: the running kernel)
obj-m := tpu.o

KDIR ?= /lib/modules/$(shell uname -r)/build

all:
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules

clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
