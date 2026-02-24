### Requirements

- pandas
- scipy
- tqdm
- torch
- torchvision
- tensorboard

### Training data
Unzip all subfolders for training to a folder, e.g.

- train/
    - train1
    - train2
    ...

Unzip all subfolders for evaluation to another folder, e.g.

- eval/
    - eval1
    - eval2
    ...

The data loader will search for subfolders in the given path.

### Train model
```
python3 train.py --train_dir 'data/train' --backbone 'resnet18' --epochs 200
```

### Evaluate
```
python3 evaluate.py --model_path autopercep_checkpoints/best_resnet18.ckpt --eval_folder 'data/eval' --backbone 'resnet18'
```