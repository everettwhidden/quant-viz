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
- Model: MLP 784 -> 64 -> 10 (50890 params)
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


## Dec 9
- set up src/quantization.py, create quantize function, simulate quantization on weights 8, 6, 4, 3, 2

**results**
| bits  | test acc |
|-------|----------|
| 32    |   96.51  |
| 8     |   96.52  |
| 6     |   96.33  |
| 4     |   95.73  |
| 3     |   91.48  |
| 2     |   6.39   | 

- gradual decline, drop from 3 to 2
- 8 bits perform better than 32, however it only got 1 more image correct (0.0001 * 10,000 = 1). Just randomness and noise.
- this means that 8 bits performed the same as 32, good to know


## Dec 10

- wrote manual forward pass in manual_forward.py
- compare my_forward(x, W1, b1, W2, b2) with model(x) on same inputs from mlp.pt and same image batch of 64

**result**
biggest diff was rounding (3e-6).

**conclusion**
Manual forward pass works the same as built-in.

## Dec 14
- changed quantize to return q(int8) and s instead of a w_hat. Accuracy sweep matches old fake-quantization results exactly.
- wrote model_size_bytes to count bytes for each bit. Calculation was consistent with expected, 4-bit (packed) ≈ 25.7 KB. This fits under the Arduino's 32KB with less than 1% accuracy loss !!!
- wrote my_forward_int, which takes quantized weights as integers (q) rather than 32 bit weights, and one scale (s) per layer. It does the matrix multiply with q, then multiplies the output by s. Verified against the rebuilt-weights forward pass: max diff ~1e-5, allclose True with atol=1e-4 (diff was rounding error).


## Dec 15
**Done**
- quantize_model with default argument, layer_name=None
- layer_sensitivity returns {name: {bits: (acc, bytes)}}
- layer_size_bytes returns byte size per layer
- model_size_bytes uses layer_size_bytes, sums all layers, returns model total

**Results**
- 3-bit: fc1-only 95.55, fc2-only 93.15, both 91.48. fc2 more sensitive at 3 bits
- 2-bit: fc1-onl\y 8.85, fc2-only 33.04, fc1 collapses harder at 2 bits
- weakest layer depends on bits

**Notes !!!**
- named_modules() gives tuple (name, module), so remb to unpack
- count scale even w no bias