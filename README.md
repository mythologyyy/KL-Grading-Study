# KL grading and test-time label leakage

Research code for a simulation of Kellgren–Lawrence grading from knee radiographs and independent bone health records. The implementation adapts the project structure and image pipeline from Songyuan Song's knee grading work. The pairing controls and repeated experiments were developed for this study.

Grade-conditioned sampling deliberately uses the reference grade at test time. These experiments measure leakage. They cannot establish a clinical benefit from patient measurements.

## Local setup

Use Python 3.14 and a CUDA GPU with bfloat16 support. Install the matching CUDA build of PyTorch and torchvision, then run `python -m pip install -r requirements.txt`.

Supply authorized local inputs under the repository root. The repository contains no data, predictions, results or model weights.

- code2.zip containing code2/knee-osteoarthritis-dataset-with-severity/{train,val,test}/{grade}/{ID}{L or R}.png
- code1.zip containing code1/UA.csv with the original field order and OP column
- lists/train.csv, lists/val.csv and lists/test.csv with image_path (grade/filename.png) and label (0 to 4). Keep both sides of an ID in one split.
- GCViT_best.pth from local training or an authorized checkpoint

The image source is Chen's OAI-derived collection (DOI 10.17632/56rmx5bjcr.1). The donor table matches the description of He’s Bone mineral density dataset (DOI 10.7910/DVN/UDZIJS). Its exact source version remains unverified. Check access terms before using any data. Original file order, split lists and weights affect exact replication.

## Run from the project root

1. `python train_multimodal.py audit` checks splits and simulated distributions.
2. `python train_vit.py PATH_TO_PRETRAINED_STATE_DICT` fits the encoder. Skip if using an existing study checkpoint.
3. `python train_baselines.py` runs the original four conditions and paired bootstrap.
4. `python extract_features.py` caches frozen image features.
5. `python train_multimodal.py` trains the repeated heads and shared-donor controls. The sensitivity loop resumes from sensitivity.csv. Use a fresh directory if inputs change.
6. `python evaluate.py` summarizes the two locally generated result tables.

Keep generated files private. The code assumes the schema and sample counts used in the study.

## Reproducibility

The default seed schedule in core/config.py was randomly drawn once and frozen before the new runs. Each comparison shares a training seed within a repeat. Each split has separate donor seeds. Set KL_LEGACY=1 for the historical manuscript settings, including the original encoder and bootstrap seeds. The new repeated-head study reuses the original frozen encoder. To train that encoder from scratch, use legacy mode for step 2. Use separate working directories for different schedules. KL_ROOT can point to a private directory containing the local inputs and outputs.
