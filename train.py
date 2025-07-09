import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from mamba_ssm import Mamba

from google.colab import drive
drive.mount('/content/drive')

import var as V


# load LS
ls = np.load(V.file_path_data_fine)
ls = ls['data']

# Scale the data
min_vals_input = np.min(ls, axis=0)
max_vals_input = np.max(ls, axis=0)
ls_scaled = ls - min_vals_input[np.newaxis, :]
ls_scaled /= (max_vals_input - min_vals_input)[np.newaxis, :]

# quick check plot (same as notebook)
time_sampling = V.time_sampling
time_steps = np.arange(0, len(ls_scaled))
num_modes_to_show = 5
plt.figure(figsize=(10, num_modes_to_show * num_modes_to_show))
for ch in range(num_modes_to_show):
    plt.subplot(num_modes_to_show, 1, ch + 1)
    plt.plot(ls_scaled[:, ch], label='Original', alpha=0.7)
    sampled_time_steps = time_steps[::time_sampling]
    plt.plot(sampled_time_steps, ls_scaled[::time_sampling, ch], label='filtered', linestyle='dashed', alpha=0.7)
    plt.title(f'Latent Space {ch + 1}')
    plt.legend()
# plt.show()

# Splitting Test and Train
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
print(f"Training on {device}")

X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

name = V.name
saved_data = {}
test_losses = []
early_stopping_counter = 0

num_epochs = V.num_epochs
batch_size, length, dim = V.batch_size, V.length, V.dim
min_test_loss = V.min_test_loss
patience = V.patience


model = Mamba(
    # This module uses roughly 3 * expand * d_model^2 parameters
    d_model=dim, # Model dimension d_model
    d_state=V.d_state,  # SSM state expansion factor
    d_conv=V.d_conv,    # Local convolution width
    expand=V.expand,    # Block expansion factor
).to("cuda")
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=V.lr_mamba)


for epoch in range(num_epochs):
    for i in range(0, len(X_train), batch_size):
        input_data = X_train[i:i+batch_size].to(device)
        target_data = y_train[i:i+batch_size].to(device)

        # Forward pass
        output = model(input_data)

        # Compute the loss
        loss = criterion(output, target_data)

        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
      for i in range(0, len(X_test), batch_size):
          # Get a batch of test data
          input_data = X_test[i:i+batch_size].to(device)
          target_data = y_test[i:i+batch_size].to(device)

          # Forward pass
          test_outputs = model(input_data)

          # Compute the test loss
          test_loss = criterion(test_outputs, target_data)
          test_losses.append(test_loss.item())

      average_test_loss = sum(test_losses) / len(test_losses)

    print('Epoch [{}/{}], Training Loss: {:.4f}, Test Loss: {:.4f}'.format(epoch+1, num_epochs, loss, average_test_loss))

    # Check for early stopping
    if average_test_loss < min_test_loss:
        min_test_loss = average_test_loss

        # Save the model checkpoint
        saved_data['train_loss'] = loss.item()
        saved_data['test_loss'] = average_test_loss
        saved_data['epoch'] = epoch
        saved_data['transformer_model_state_dict'] = model.state_dict()
        saved_data['optimizer_state_dict'] = optimizer.state_dict()
        torch.save(saved_data, f'{name}.pth')
        #!cp {name}.pth /content/drive/MyDrive/J/CNN_TEO/CNNAE/

        early_stopping_counter = 0  # Reset the counter
    else:
        early_stopping_counter += 1  # Increment the counter

        # If the test loss does not improve for 'patience' epochs, stop training
        if early_stopping_counter >= patience:
            print('Early stopping after {} epochs without improvement.'.format(patience))
            break
