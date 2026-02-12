model_cfg = {
    "MODEL": {
        "EXTRA": {
            "STAGE1": {
                "BLOCK": "BOTTLENECK",
                "FUSE_METHOD": "SUM",
                "NUM_BLOCKS": [4],
                "NUM_CHANNELS": [64],
                "NUM_MODULES": 1,
                "NUM_RANCHES": 1,
            },
            "STAGE2": {
                "BLOCK": "BASIC",
                "FUSE_METHOD": "SUM",
                "NUM_BLOCKS": [4, 4],
                "NUM_BRANCHES": 2,
                "NUM_CHANNELS": [18, 36],
                "NUM_MODULES": 1,
            },
            "STAGE3": {
                "BLOCK": "BASIC",
                "FUSE_METHOD": "SUM",
                "NUM_BLOCKS": [4, 4, 4],
                "NUM_BRANCHES": 3,
                "NUM_CHANNELS": [18, 36, 72],
                "NUM_MODULES": 4,
            },
            "STAGE4": {
                "BLOCK": "BASIC",
                "FUSE_METHOD": "SUM",
                "NUM_BLOCKS": [4, 4, 4, 4],
                "NUM_BRANCHES": 4,
                "NUM_CHANNELS": [18, 36, 72, 144],
                "NUM_MODULES": 3,
            },
        },
        "HEATMAP_SIZE": [64, 64],
        "IMAGE_SIZE": [224, 224],
        "INIT_WEIGHTS": True,
        "NAME": "cls_hrnet",
        "NUM_CLASSES": 1000,
        "NUM_JOINTS": 17,
        "PRETRAINED": {
            "SIGMA": 2,
            "TAG_PER_JOINT": True,
            "TARGET_TYPE": "gaussian",
        }
    }
}