
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvAutoencoder(nn.Module):

    def __init__(self):
        super().__init__()

        # =========================
        # ENCODER
        # =========================

        self.encoder = nn.Sequential(

            # Input: 1 x 64 x 640
            nn.Conv2d(
                in_channels=1,
                out_channels=16,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.LeakyReLU(0.1),

            # Output: 16 x 32 x 320
            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.LeakyReLU(0.1),

            # Output: 32 x 16 x 160
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.LeakyReLU(0.1),

            # Output: 64 x 8 x 80
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.LeakyReLU(0.1)

            # Latent: 128 x 4 x 40
        )

        # =========================
        # DECODER
        # =========================

        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(
                in_channels=128,
                out_channels=64,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),
            nn.LeakyReLU(0.1),

            # Output: 64 x 8 x 80
            nn.ConvTranspose2d(
                in_channels=64,
                out_channels=32,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),
            nn.LeakyReLU(0.1),

            # Output: 32 x 16 x 160
            nn.ConvTranspose2d(
                in_channels=32,
                out_channels=16,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),
            nn.LeakyReLU(0.1),

            # Output: 16 x 32 x 320
            nn.ConvTranspose2d(
                in_channels=16,
                out_channels=1,
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1
            ),

            # Membatasi output ke rentang 0 sampai 1
            nn.Sigmoid()
        )

    def forward(self, x):

        # Menyimpan ukuran asli input
        original_height = x.shape[-2]
        original_width = x.shape[-1]

        # Menghitung padding agar dimensinya kelipatan 16
        pad_height = (16 - original_height % 16) % 16
        pad_width = (16 - original_width % 16) % 16

        # Menambahkan padding jika diperlukan
        if pad_height > 0 or pad_width > 0:
            x = F.pad(
                x,
                (0, pad_width, 0, pad_height),
                mode="replicate"
            )

        # Proses encoder
        encoded = self.encoder(x)

        # Proses decoder
        reconstructed = self.decoder(encoded)

        # Menghapus padding agar ukurannya sama seperti input
        reconstructed = reconstructed[
            ...,
            :original_height,
            :original_width
        ]

        return reconstructed
