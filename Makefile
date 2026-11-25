# Default C compiler.
CCOMP=gcc

# Default CUDA compiler.
NVCOMP=nvcc

# Default archive utility.
ARC=ar

##################### OS Detection & Configuration #####################

UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
    include darwin.mk
else
    # Default to Linux if not Mac
    include linux.mk
endif

##################### Global Settings #####################

CCOMP_FLAGS=-std=c11 -Wall -pedantic -fPIC -fopenmp
CLINK_FLAGS=-Wall -fopenmp
ARC_FLAGS=-rcs

ifdef CUDA_ARCH
    CUDA_ARCH_FLAG=-arch=$(CUDA_ARCH)
else
    CUDA_ARCH_FLAG=
endif

# Compilation mode:
# 'release' -> heavy optimizations (-O3) and no debugging.
# 'debug' -> no extra optimizations and debugging enabled.
COMPILE_MODE=release

ifeq ($(COMPILE_MODE), debug)
    CCOMP_FLAGS+= -g
endif
ifeq ($(COMPILE_MODE), release)
    CCOMP_FLAGS+= -O3
endif

# Installation mode:
# "static" -> installs behema as a static library (archive).
# "dynamic" -> installs behema as a dynamic library.
INSTALL_MODE=dynamic

NVCOMP_FLAGS=--compiler-options '-fPIC' -G $(CUDA_ARCH_FLAG)
NVLINK_FLAGS=$(CUDA_ARCH_FLAG)

STD_LIBS=-lm $(STD_LIBS_EXTRA)
CUDA_STD_LIBS=-lcudart

SRC_DIR=./src
TEST_DIR=./tests
BLD_DIR=./bld
BIN_DIR=./bin

# Adds BLD_DIR to object parameter names.
OBJS=$(patsubst %.o,$(BLD_DIR)/%.o,$^)

MKDIR=mkdir -p
RM=rm -rf

##################### Targets #####################

all: std

install: std-install

# Installs all header files to the default include dir.
install-headers:
	@printf "\nInstalling headers...\n\n"
	sudo $(MKDIR) $(HDR_DST_DIR)/behema
	sudo cp $(SRC_DIR)/*.h $(HDR_DST_DIR)/behema


# Installs the generated lib file to the default lib dir.
install-lib:
ifneq ($(INSTALL_MODE), static)
	@printf "\nInstalling dynamic library ($(LIB_EXT))...\n\n"
	sudo cp $(BLD_DIR)/libbehema$(LIB_EXT) $(LIB_DST_DIR)/
endif
ifeq ($(INSTALL_MODE), static)
	@printf "\nInstalling static library...\n\n"
	sudo cp $(BLD_DIR)/libbehema.a $(LIB_DST_DIR)/
endif


# Installs the library files (headers and compiled) into the default system lookup folders.
std-install: uninstall std install-headers install-lib
	@printf "\nInstallation complete!\n\n"

cuda-install: uninstall cuda install-headers install-lib
	@printf "\nInstallation complete!\n\n"


# Uninstalls any previous installation.
uninstall: clean
	sudo $(RM) $(HDR_DST_DIR)/behema
	sudo $(RM) $(LIB_DST_DIR)/libbehema$(LIB_EXT)
	sudo $(RM) $(LIB_DST_DIR)/libbehema.a
	@printf "\nSuccessfully uninstalled.\n\n"

std: create std-build
cuda: create cuda-build

# Builds all library files.
# NOTE: We use $(LDFLAGS_LIB) instead of hardcoded -shared
std-build: cortex.o input.o utils.o population.o behema_std.o
	$(CCOMP) $(CLINK_FLAGS) $(LDFLAGS_LIB) $(OBJS) $(STD_LIBS) -o $(BLD_DIR)/libbehema$(LIB_EXT)
	$(ARC) $(ARC_FLAGS) $(BLD_DIR)/libbehema.a $(OBJS)
	@printf "\nCompiled $@!\n"

cuda-build: cortex.o input.o utils.o population.o behema_cuda.o
	$(NVCOMP) $(NVLINK_FLAGS) $(NV_LDFLAGS_LIB) $(OBJS) $(CUDA_STD_LIBS) -o $(BLD_DIR)/libbehema$(LIB_EXT)
	$(ARC) $(ARC_FLAGS) $(BLD_DIR)/libbehema.a $(OBJS)
	@printf "\nCompiled $@!\n"


# Builds object files from source.
%.o: $(SRC_DIR)/%.c
	$(CCOMP) $(CCOMP_FLAGS) -c $^ -o $(BLD_DIR)/$@

%.o: $(SRC_DIR)/%.cu
	$(NVCOMP) $(NVCOMP_FLAGS) -c $^ -o $(BLD_DIR)/$@


# Builds and runs all tests against the freshly built static library (no installation needed).
test: std
	$(CCOMP) $(CCOMP_FLAGS) -I$(SRC_DIR) $(TEST_DIR)/*.c $(BLD_DIR)/libbehema.a $(STD_LIBS) $(CLINK_FLAGS) -o $(BIN_DIR)/run_tests
	@printf "\nRunning tests...\n\n"
	$(BIN_DIR)/run_tests

# Builds and runs the loop-order bias diagnostic (not a pass/fail test).
bias: std
	$(CCOMP) $(CCOMP_FLAGS) -I$(SRC_DIR) $(TEST_DIR)/bias/bias.c $(BLD_DIR)/libbehema.a $(STD_LIBS) $(CLINK_FLAGS) -o $(BIN_DIR)/bias
	$(BIN_DIR)/bias

# Builds and runs the delayed-reward diagnostic (not a pass/fail test).
reward: std
	$(CCOMP) $(CCOMP_FLAGS) -I$(SRC_DIR) $(TEST_DIR)/reward/reward.c $(BLD_DIR)/libbehema.a $(STD_LIBS) $(CLINK_FLAGS) -o $(BIN_DIR)/reward
	# The cortex is small, so a single thread is much faster: with many threads most time goes into OpenMP synchronization.
	OMP_NUM_THREADS=1 $(BIN_DIR)/reward


# Builds and runs the phototaxis experiment: evolves cortices that steer a simulated robot towards a light.
phototaxis: std
	$(CCOMP) $(CCOMP_FLAGS) -I$(SRC_DIR) ./experiments/phototaxis/phototaxis.c $(BLD_DIR)/libbehema.a $(STD_LIBS) $(CLINK_FLAGS) -o $(BIN_DIR)/phototaxis
	$(BIN_DIR)/phototaxis

# Builds and runs the phototaxis probe: measures whether newborn brains' wheels respond to which side the light is on.
# Runs once without homeostatic plasticity and once with it (max synscale chance, target pulse 8), for comparison.
probe: std
	$(CCOMP) $(CCOMP_FLAGS) -I$(SRC_DIR) ./experiments/phototaxis/probe.c $(BLD_DIR)/libbehema.a $(STD_LIBS) $(CLINK_FLAGS) -o $(BIN_DIR)/probe
	$(BIN_DIR)/probe
	@printf "\n"
	$(BIN_DIR)/probe 0xFFFF 8


# Creates temporary working directories.
create:
	$(MKDIR) $(BLD_DIR)
	$(MKDIR) $(BIN_DIR)

# Removes temporary working directories.
clean:
	$(RM) $(BLD_DIR)
	$(RM) $(BIN_DIR)