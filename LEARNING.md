# One XOR sample, end to end

Open a fresh lab. Leave **Sample 3** selected and click **Step Mode**. Click **Step Forward** through the calculations. Use **Apply Gradient Update** once. The walkthrough uses the default Xavier uniform initialization, NumPy default_rng with seed 42, zero biases, four Tanh units, a Sigmoid output, binary cross entropy and SGD with learning rate 0.1.

The displayed values below are rounded. The engine retains float64 precision. The ordinary **Train One Step** button averages the four examples under the default settings. This guide follows **one** example instead.

## 1–2 · Select and load

XOR answers 1 when exactly one bit is on. Our input x = [1, 0] has target y = 1. Gates bypass standardization. The first row of the weight matrix connects x₁ to all four hidden units. The second connects x₂. Because x₂ is zero, none of its incoming contributions affect this prediction.

## 3–4 · Compute a weighted sum and bend it

Select H1-N3. Its two weights are 0.71719584 and 0.52227940. Its bias starts at zero.

    z₃ = 1 × 0.71719584 + 0 × 0.52227940 + 0 = 0.71719584
    a₃ = tanh(z₃) = 0.61516934
    slope = 1 − a₃² = 0.62156669

The other units follow the same recipe. Each column below is one neuron.

| Quantity | H1-N1 | H1-N2 | H1-N3 | H1-N4 |
|---|---:|---:|---:|---:|
| Sum z | 0.547912 | −0.122243 | 0.717196 | 0.394736 |
| Activation a | 0.498954 | −0.121638 | 0.615169 | 0.375436 |
| Slope | 0.751045 | 0.985204 | 0.621567 | 0.859048 |
| Weight to output | −0.814762 | −0.108699 | −0.283067 | 0.934995 |
| Contribution to output | −0.406529 | 0.013222 | −0.174134 | 0.351031 |

## 5–7 · Predict, compare and score

Add the last row and zero output bias. The output logit is −0.21641027. Sigmoid turns it into a probability.

    p = 1 / (1 + exp(0.21641027)) = 0.44610760
    error = p − y = −0.55389240
    L = −[y ln(p) + (1−y) ln(1−p)] = −ln(p) = 0.80719510

At a 0.5 cutoff the model chooses 0. This is wrong. The loss also captures how confident that guess was.

## 8–10 · Send responsibility backwards

A derivative measures how quickly a result changes when one input changes. The chain rule multiplies these local sensitivities along a path. For this target, the derivative of −ln(p) is −1/p. Multiply by the Sigmoid slope p(1−p) and get p−1. For either binary target the combined derivative with respect to the logit is p−y.

    output δ = −0.55389240
    gradient of the H1-N3 → Y1 weight = 0.61516934 × δ = −0.34073762
    gradient of output bias = δ

To reach hidden unit 3, multiply by its **old** outgoing weight and its Tanh slope.

    hidden δ₃ = −0.55389240 × (−0.28306735) × 0.62156669 = 0.09745473
    ∂L/∂w₁₃ = 1 × δ₃ = 0.09745473
    ∂L/∂w₂₃ = 0 × δ₃ = 0
    ∂L/∂b₃ = δ₃

The four hidden deltas are [0.338940, 0.059317, 0.097455, −0.444890]. A zero input gives a zero weight gradient here. Its bias still affects the sum, so that gradient can be nonzero. The model has made no changes yet.

## 11 · Update all parameters together

SGD subtracts 0.1 times each gradient from the corresponding old parameter. The update column is signed.

| Parameter | Old | Gradient | Update | New |
|---|---:|---:|---:|---:|
| X1 → H1-N3 | 0.717196 | 0.097455 | −0.009745 | 0.707450 |
| X2 → H1-N3 | 0.522279 | 0 | 0 | 0.522279 |
| H1-N3 bias | 0 | 0.097455 | −0.009745 | −0.009745 |
| H1-N3 → Y1 | −0.283067 | −0.340738 | 0.034074 | −0.248994 |
| Output bias | 0 | −0.553892 | 0.055389 | 0.055389 |

## 12 · Check the result

The updated hidden vector is [0.446343, −0.133308, 0.602909, 0.449213]. The output logit is −0.00131710. Its probability rose to **0.49967072** and loss fell to **0.69380595**. The rounded node reads 0.50, but the precise score remains below 0.5. The model improved without crossing the classification threshold.

Reset, then train 3,000 full-batch epochs. In truth-table order, the probabilities are approximately [0.002058, 0.990733, 0.990556, 0.012325]. All four labels now match. This checks the whole gate. It says nothing about independent validation performance.

Run the reproducibility test with `python -m pytest -q tests/test_session.py -k walkthrough`.

