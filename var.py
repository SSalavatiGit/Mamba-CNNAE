# shared paths / hyperparams
# (still on colab paths for now)

# data
file_path_data_fine = '/content/drive/MyDrive/J/CNN_TEO/CNNAE/LS_alpha0.npz'
vae_ckpt = '/content/drive/MyDrive/J/CNN_TEO/CNNAE/CAE_LS20.pth'

# windowing
test_size = 0.7
window_size = 400
prediction_window = 400

# mamba train
name = 'MAMBA'
num_epochs = 10000
batch_size = 100
length = 50
dim = 20
min_test_loss = 10000
patience = 20
lr_mamba = 0.00005

# d_state etc for mamba
d_state = 128
d_conv = 4
expand = 2

# vae stuff (used in postprocess)
z_dim = 20
lr_vae = 0.0001
vae_batch_size = 64
vae_input_shape = (10, 192)

# plotting
time_sampling = 20
num_modes_to_show = 20
