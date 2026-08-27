"""Three-channel discriminator used by RGB super-resolution GAN training."""

from .discriminator import UNetDiscriminatorSN


def make_model(args):
    """Build a BGR/RGB U-Net discriminator without altering the mono D."""
    return UNetDiscriminatorSN(num_in_ch=3, num_feat=64, skip_connection=True)
