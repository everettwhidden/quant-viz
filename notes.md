## Dec 4 pt 1
- set up venv, torch, git. 
- mnist
- fixed bug: looped over ax instead of ax.flat (dont do again for 2d+ arrays)
- next: build nlp, flatten 28x28 to 784 ^^^.

## Dec 4 pt 2
- built initial model
- ran eval to test model pre-training, accuracy was ~13%
- bugs (dont do again): circular import, argument order, indentation

## Dec 8
**setup, 32-bit model baseline**
- Model: MLP 784 -> 64 -> 10 (50690 params)
- Data: MNIST, 60k train / 10k test
- Loss: CrossEntropyLoss, Optimizer: Adam, lr: 0.001
- Batch size 64, 5 epochs, seed 0
- Saved to results/mlp.pt

**results**
| epoch | test acc |
|-------|----------|
| 1     |   93.36  |
| 2     |   95.06  |
| 3     |   96.21  |
| 4     |   96.50  |
| 5     |   96.51  |
- Baseline (saved model): 96.51%
- Loss: started ~2.3, ended ~0.06
- Saved to results/mlp.pt
- ran check_baseline() multiple times, verfied baseline

**note !!!!**
- Training loop: optimize, forward, loss, backward, step
- loss.backward() computes gradients, step() updates weights
