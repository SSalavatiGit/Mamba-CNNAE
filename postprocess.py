import shutil
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from scipy.linalg import norm
import seaborn as sns

from google.colab import drive
drive.mount('/content/drive')

import var as V
from models import VAE


# need predict output
out = np.load('pred_out.npz')
ls_actual = out['ls_actual']
ls_prediction = out['ls_prediction']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

z_dim = V.z_dim
lr = V.lr_vae

# create model
vae = VAE(torch.rand(V.vae_input_shape).shape, z_dim).to(device)
optimizer = optim.Adam(vae.parameters(), lr=lr)
print(vae)

# same as notebook - copy ckpt locally then load
shutil.copy(V.vae_ckpt, './CAE_LS20.pth')
vae.load('CAE_LS20.pth', optimizer)

# Reconstruct Back LS
decoded_actual = vae.forward_decoder(torch.tensor(ls_actual, dtype=torch.float32).to(device)).detach().cpu().numpy()
decoded_predict = vae.forward_decoder(torch.tensor(ls_prediction, dtype=torch.float32).to(device)).detach().cpu().numpy()


# Post Processing
RelErrFull = np.zeros((len(decoded_actual), decoded_actual.shape[1]))
for ch in range (decoded_actual.shape[1]):
  for t in range(len(decoded_actual)):
          RelErrFull[t, ch] = (norm(decoded_actual[t,ch,:] - decoded_predict[t,ch,:])/norm(decoded_actual[t,ch,:]) ) * 100


num_channels = decoded_actual.shape[1]
time_sampling = V.time_sampling
time_steps = np.arange(0, len(decoded_actual))
colors = sns.color_palette('deep', n_colors=num_channels)
for ch in range(0, num_channels, int(num_channels/2)):
  for j in range(ch, ch+int(num_channels/2)):
    sampled_time_steps = time_steps[::time_sampling]
    plt.plot(sampled_time_steps, RelErrFull[::time_sampling, j], label=f'Variable {j + 1}', color=colors[j], linewidth=1)
  plt.xlabel('Time Steps')
  plt.ylabel('Error %')
  plt.title(f'Prediction Error of Variables: {ch + 1} to {ch + int(num_channels/2)}')
  plt.legend()
  plt.ylim(0.0, 100)
  plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
  plt.show()


# Reconstruction at a few time instances
# (was separate cells in the notebook)
times = [4000, 4100, 4200, 4300, 4400, 4543]
num = 10
for t in times:
    colors = sns.color_palette('deep', n_colors=2)
    ch = 1

    num_channels = decoded_actual.shape[1]
    colors = sns.color_palette('deep', n_colors=num_channels)
    for ch in range(0, num_channels, int(num_channels/num_channels)):
      for j in range(ch, ch+int(num_channels/num_channels)):
        plt.plot(np.arange(0, decoded_actual.shape[2]), decoded_actual[t, j, :], label='Actual', alpha=0.9, color=colors[j])
        plt.plot(np.arange(0, decoded_predict.shape[2]), decoded_predict[t, j, :], label='Predicted', alpha=0.9, color=colors[j], linestyle='--')
      plt.xlabel('Location')
      plt.ylabel('Scaled Value')
      plt.title(f'Variables: {ch + 1}, @t = {t} ')
      plt.legend()
      plt.ylim(0.0, 1)
      #plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
      plt.show()
