# VLA-KL data entry points

This directory is a stable path layout for VLA-KL Alpamayo-1.5 CoC training.
The large files stay outside Git; create the machine-local entry links below
on each host:

```text
sample/       -> <raw sample root>
train_labels/ -> <formal-label version used for training>
val_labels/   -> <formal-label version used for validation>
checkpoint/   -> <converted Alpamayo-1.5 A1-format checkpoint>
```

All approved label versions use one directory layout:
`formal_labels/<group>/<policy>/<version>/`. The current label catalog is:

```text
formal_labels/20261019_lin_007_out/policy_v010/v002/  (9 events, training)
formal_labels/20261105_008_out/policy_v008/v001/      (39 events, additional training)
formal_labels/20261111_BB_008_out/policy_v001/v001/   (24 events, validation)
```

The labels remain on the data disk; these local links provide one consistent
catalog without copying or changing the source files. `train_labels/`,
`val_labels/`, and `train_labels_20261105_008/` are compatibility shortcuts to
the corresponding catalog entries.

For example, on the development host:

```bash
cd /path/to/alpamayo-recipes
mkdir -p data/vla_kl
ln -s /mnt/disk3/vla_kl/sample data/vla_kl/sample
mkdir -p data/vla_kl/formal_labels/20261019_lin_007_out/policy_v010
mkdir -p data/vla_kl/formal_labels/20261105_008_out/policy_v008
mkdir -p data/vla_kl/formal_labels/20261111_BB_008_out/policy_v001
ln -s /path/to/formal_labels/20261019_lin_007_out/policy_v010/v002 data/vla_kl/formal_labels/20261019_lin_007_out/policy_v010/v002
ln -s /path/to/formal_labels/20261105_008_out/policy_v008/v001 data/vla_kl/formal_labels/20261105_008_out/policy_v008/v001
ln -s /path/to/formal_labels/20261111_BB_008_out/policy_v001/v001 data/vla_kl/formal_labels/20261111_BB_008_out/policy_v001/v001
ln -s formal_labels/20261019_lin_007_out/policy_v010/v002 data/vla_kl/train_labels
ln -s formal_labels/20261111_BB_008_out/policy_v001/v001 data/vla_kl/val_labels
ln -s formal_labels/20261105_008_out/policy_v008/v001 data/vla_kl/train_labels_20261105_008
ln -s /mnt/disk1/models/Alpamayo-1.5-10B-A1-official data/vla_kl/checkpoint_official
```

The symlink targets are intentionally ignored by Git. On another machine,
recreate the same names with that machine's mount points. Check the layout with:

```bash
find -L data/vla_kl -maxdepth 2 -type d -print
test -f data/vla_kl/formal_labels/20261019_lin_007_out/policy_v010/v002/manifest.json
test -f data/vla_kl/formal_labels/20261105_008_out/policy_v008/v001/manifest.json
test -f data/vla_kl/formal_labels/20261111_BB_008_out/policy_v001/v001/manifest.json
test -f data/vla_kl/checkpoint_official/config.json
test -f data/vla_kl/train_labels_20261105_008/manifest.json
```

The training launcher can then use these stable paths:

```bash
export LOCAL_COC_SAMPLE_ROOT="$PWD/data/vla_kl/sample"
export LOCAL_COC_TRAIN_VERSIONS="$PWD/data/vla_kl/train_labels"
export LOCAL_COC_VAL_VERSIONS="$PWD/data/vla_kl/val_labels"
export ALPAMAYO_A1_CHECKPOINT="$PWD/data/vla_kl/checkpoint_official"
```

To include the new approved version in a run, use the dedicated configuration:

```bash
./recipes/alpamayo1_5_sft/scripts/train_vla_kl_lora_with_20261105.sh
```

That configuration combines the 20261019 and 20261105 catalog versions for
training and keeps the 20261111 version for validation. Existing shortcut paths
remain available for older commands.
