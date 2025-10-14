# about dataset
data_name = 'slim'
sub_data_type = 'Gender'
split_type = 'across_ind'
net_type = 'sample'

# about model
conv = 'sage'
read_out_type = 'mean'
num_edges = 10
hidden_feats = 128
out_feats = 128
use_init_struc = False
with_contrast = True
structure_learning = True
cuda = 'cuda:0'

# about training
lr = 0.001
epochs = 1000
batch_size = 32
patience_threashold = 50