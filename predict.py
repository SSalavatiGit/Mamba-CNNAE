import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from mamba_ssm import Mamba

from google.colab import drive
drive.mount('/content/drive')

import var as V


# load + scale (same as train)
ls = np.load(V.file_path_data_fine)
ls = ls['data']

min_vals_input = np.min(ls, axis=0)
max_vals_input = np.max(ls, axis=0)
ls_scaled = ls - min_vals_input[np.newaxis, :]
ls_scaled /= (max_vals_input - min_vals_input)[np.newaxis, :]

test_size = V.test_size
window_size = V.window_size
prediction_window = V.prediction_window

X, y = [], []
for i in range(len(ls_scaled) - window_size - prediction_window):
    input_window = ls_scaled[i : i + window_size]
    output_window = ls_scaled[i + window_size : i + window_size + prediction_window]
    X.append(input_window)
    y.append(output_window)

X = np.array(X)
y = np.array(y)
X_tensor = torch.FloatTensor(X)
y_tensor = torch.FloatTensor(y)

X_train, X_test, y_train, y_test = train_test_split(X_tensor, y_tensor, test_size=test_size, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on {device}")

X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

dim = V.dim
model = Mamba(
    d_model=dim,
    d_state=V.d_state,
    d_conv=V.d_conv,
    expand=V.expand,
).to(device)

# load best ckpt from train
ckpt = torch.load(f'{V.name}.pth', map_location=device)
model.load_state_dict(ckpt['transformer_model_state_dict'])
model.eval()
print('loaded', V.name, 'epoch', ckpt.get('epoch'))


# LS prediction vs original-filtered LS (rolling)
with torch.no_grad():
    x = X_test[0:1, :, :]  # Take the first input window
    x = torch.tensor(x, dtype=torch.float32).to(device)
    model.eval()
    pred_final = []

    for i in range(1, X_test.shape[0] - prediction_window + 1, prediction_window):
        predict = model(x)
        pred_final.append(predict.cpu().detach().numpy())
        # Update input window for the next prediction
        x = x.cpu().detach().numpy()
        x = x[:, prediction_window:, :]  # Remove the first prediction_window rows
        zeros = np.zeros((1, prediction_window, ls.shape[1]), dtype=np.float32)
        x = np.concatenate((x, zeros), axis=1)  # Add zeros for the next prediction window
        x[:, -prediction_window:, :] = predict.cpu().detach().numpy()  # Update the last row with the prediction
        x = torch.tensor(x, dtype=torch.float32).to(device)

    pred_final = np.concatenate(pred_final, axis=1).reshape(-1, ls.shape[1])

print(pred_final.shape)

plt.rcParams["font.family"] = "DejaVu Sans"

num_modes_to_show = V.num_modes_to_show
plt.figure(figsize=(6, .2*num_modes_to_show * num_modes_to_show))
for ch in range(num_modes_to_show):
    plt.subplot(num_modes_to_show, 1, ch + 1)
    plt.plot(ls_scaled[-len(pred_final):, ch], label='Actual', alpha=0.7)
    plt.plot(pred_final[:, ch], label='Prediction', alpha=0.8)
    plt.title(f'temporal Coefficient {ch + 1}')
    plt.ylim(0, 1)
    plt.legend()
# plt.show()


# LS prediction (full) vs original LS
pred_full = np.copy(ls_scaled)
pred_full[-len(pred_final):, :] = pred_final

plt.figure(figsize=(6, .2*num_modes_to_show * num_modes_to_show))
for ch in range(num_modes_to_show):
    plt.subplot(num_modes_to_show, 1, ch + 1)
    plt.plot(ls_scaled[:, ch], label='Actual', alpha=0.7)
    plt.plot(pred_full[:, ch], label='Prediction', alpha=0.8)
    plt.title(f'temporal Coefficient {ch + 1}')
    plt.ylim(0, 1)
    plt.legend()


# Unscale LS
ls_actual = ls_scaled * (max_vals_input - min_vals_input)[np.newaxis, :]
ls_actual += min_vals_input[np.newaxis, :]

ls_prediction = pred_full * (max_vals_input - min_vals_input)[np.newaxis, :]
ls_prediction += min_vals_input[np.newaxis, :]

plt.figure(figsize=(6, .2*num_modes_to_show * num_modes_to_show))
for ch in range(num_modes_to_show):
    plt.subplot(num_modes_to_show, 1, ch + 1)
    plt.plot(ls_actual[:, ch], label='Actual', alpha=0.7)
    plt.plot(ls_prediction[:, ch], label='Prediction', alpha=0.8)
    plt.title(f'temporal Coefficient {ch + 1}')
    plt.legend()

# dump for postprocess
np.savez('pred_out.npz',
         pred_final=pred_final,
         pred_full=pred_full,
         ls_scaled=ls_scaled,
         ls_actual=ls_actual,
         ls_prediction=ls_prediction,
         min_vals_input=min_vals_input,
         max_vals_input=max_vals_input)
print('saved pred_out.npz')
