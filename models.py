import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class VAE(nn.Module):
    def __init__(self, input_shape, z_dim):
        super().__init__()

        self.z_dim = z_dim
        self.input_shape = input_shape

        # encoder
        self.encoder_conv = nn.Sequential(
            nn.Conv1d(10, 128, 3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(),
            nn.Conv1d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(),
            nn.Conv1d(256, 256, 3, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(),
            nn.Conv1d(256, 256, 3, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.LeakyReLU()
        )
        self.conv_out_size = self._get_conv_out_size(input_shape)
        self.mu = nn.Sequential(
            nn.Linear(self.conv_out_size, z_dim),
            #nn.Tanh(),
            nn.Dropout(0.2)
        )
        self.log_var = nn.Sequential(
            nn.Linear(self.conv_out_size, z_dim),
            #nn.Tanh(),
            nn.Dropout(0.2)
        )

        # decoder
        self.decoder_linear = nn.Sequential(
            nn.Linear(z_dim, self.conv_out_size),
            nn.LeakyReLU(),
            nn.Dropout(0.2)
        )
        self.decoder_conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.ConvTranspose1d(256, 256, 3, stride=1, padding=1),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.ConvTranspose1d(256, 256, 3, stride=1, padding=1),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.ConvTranspose1d(256, 128, 3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.ConvTranspose1d(128, 10, 3, stride=1, padding=1),
            nn.Sigmoid()
        )

    def forward_encoder(self, x):
        x = self.encoder_conv(x)
        x = x.view(x.size()[0], -1)
        ls = self.mu(x)
        return ls

    def forward_decoder(self, x):
        x = self.decoder_linear(x)
        x = x.view(x.size()[0], *self.conv_out_shape[1:])
        x = self.decoder_conv(x)
        return x

    def forward(self, x):
        mu_p = self.forward_encoder(x)
        output = self.forward_decoder(mu_p)
        return output

    def _get_conv_out_size(self, shape):
        out = self.encoder_conv(torch.zeros(1, *shape))
        self.conv_out_shape = out.size()
        return int(np.prod(self.conv_out_shape))

    def save(self, where, optimizer):
        dump = {'z_dim': self.z_dim,
                'input_shape': self.input_shape,
                'optimizer_state_dict': optimizer.state_dict(),
                'state_dict': self.state_dict()}
        torch.save(dump, where)

    def get_latent_space(self, x):
        x = self.encoder_conv(x)
        x = x.view(x.size()[0], -1)
        ls = self.mu(x)
        return ls

    def load(self, where, optimizer):
        checkpoint = torch.load(where)
        self.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])


def kl_loss(mu, log_var):
    # TODO: dividir entre el numero de batches?
    return -0.5 * torch.mean(1 + log_var - mu.pow(2) - torch.exp(log_var))


def r_loss(y_train, y_pred):
    #print(y_train.shape)
    #print(y_pred.shape)
    r_loss = torch.mean((y_train - y_pred) ** 2)
    return r_loss


class CustomDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __getitem__(self, index):
        sample = self.data[index]
        # Preprocess or transform the sample if needed
        return sample

    def __len__(self):
        return len(self.data)
