from models.FusePrior import FuseBlock
from models.HandPose import HandPose
from models.TransBlock import TransHOI
from models.Hasson19.handnet import HandNet

def get_model(cfg):
    if cfg.model_name == 'FuseBlock':
        model = FuseBlock()
    elif cfg.model_name == 'HandPose':
        model = HandPose()
    elif cfg.model_name == 'TransHOI':
        model = TransHOI()
    elif cfg.model_name == 'Hasson19':
        model = HandNet(
            resnet_version=50,
            atlas_lambda=1,
            atlas_final_lambda=1,
        )
    return model