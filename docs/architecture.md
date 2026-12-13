# Architecture

MONAI DynUNet has one input and one output channel, four levels of 16, 24, 32 and 48 channels, kernel size three, group normalization with eight groups and three upsampling stages. The planar network halves both spatial axes three times. The volumetric model preserves depth with stride (1,2,2). XY dimensions must be divisible by eight. See models.py for the shared skip hierarchy and progressive_transfer.md for its initialization.
