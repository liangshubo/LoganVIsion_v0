import torch
import torch.nn as nn

from torchvision import models
# import ssl
# ssl._create_default_https_context = ssl._create_unverified_context


class PerceptualLoss(nn.Module):
    def __init__(self) -> None:
        super(PerceptualLoss, self).__init__()
        self.criterion: nn.MSELoss = nn.MSELoss()
        self.contentFunc: nn.Sequential = self.vgg()

    def vgg(self) -> nn.Sequential:
        conv_3_3_layer: int = 10
        cnn: nn.Sequential = models.vgg19(pretrained=True).features
        cnn = cnn.cuda()

        model: nn.Sequential = nn.Sequential()
        model = model.cuda()

        for i, layer in enumerate(list(cnn)):
            model.add_module(str(i), layer)
            if i == conv_3_3_layer:
                break

        return model

    def forward(self, fakeIm: torch.Tensor, realIm: torch.Tensor) -> torch.Tensor:
        f_fake: torch.Tensor = self.contentFunc.forward(torch.cat([fakeIm, fakeIm, fakeIm], dim=1))
        f_real: torch.Tensor = self.contentFunc.forward(torch.cat([realIm, realIm, realIm], dim=1))
        f_real_no_grad: torch.Tensor = f_real.detach()
        loss: torch.Tensor = self.criterion(f_fake, f_real_no_grad)
        return loss


a: PerceptualLoss = PerceptualLoss()