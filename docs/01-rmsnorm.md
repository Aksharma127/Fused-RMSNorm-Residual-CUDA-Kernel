# Lesson 1 · Understanding RMSNorm

[Project overview](../README.md)

Imagine a Transformer processing one token. At a particular layer, the token is represented by a row of numbers called **features**. We will use just four so that we can do every calculation by hand.

$$
x = [3,-4,0,0] \qquad x' = [30,-40,0,0]
$$

The second row is ten times as large. The signs, proportions and positions are the same. What if the next layer needs to recognize that shared pattern, even when the numbers arrive at very different scales?

## Why control the scale?

Suppose the next layer multiplies the first feature by two and adds the second. For the first row it gets $2(3)-4=2$. For the second it gets $2(30)-40=20$. The same pattern now produces a tenfold change in that layer's output.

As numbers pass through many layers, their scale can change repeatedly. A more consistent input scale can make the network easier to train. **Root Mean Square Normalization (RMSNorm)** gives each row its own scale factor. It divides every feature in the row by the same positive number. This preserves relative magnitudes and signs before the learned weights are applied.

## How big is a row?

A plain average can hide large values. The average of $[5,-5]$ is zero, even though both values have magnitude five. Squaring each value first prevents positive and negative values from cancelling.

Read **root mean square** from right to left to get the order of operations.

1. **Square** each value so both signs contribute.
2. **Take the mean** so the result accounts for the number of features.
3. **Take the square root** to return to the original units.

For a row of $d$ features, this gives one number.

$$
\operatorname{RMS}(x) = \sqrt{\frac{x_1^2 + x_2^2 + \cdots + x_d^2}{d}}
$$

That number is the **RMS**. Dividing the row by it is the normalization step.

## Work through one row

Take $x=[3,-4,0,0]$. We will use unit weights and temporarily set the small safety term $\epsilon$ to zero. This row has a nonzero RMS, so the arithmetic is safe.

| Step | Calculation | Result |
|---|---|---|
| Square each feature | $[3^2,(-4)^2,0^2,0^2]$ | $[9,16,0,0]$ |
| Average the squares | $(9+16+0+0)/4$ | $6.25$ |
| Take the root | $\sqrt{6.25}$ | $2.5$ |
| Divide the original features by the RMS | $[3/2.5,-4/2.5,0,0]$ | $[1.2,-1.6,0,0]$ |

The negative sign survives because we divide the original features. The squares were only used to calculate the shared denominator.

**Check your result.** The new row has RMS one.

$$
\sqrt{\frac{1.2^2+(-1.6)^2+0+0}{4}}
= \sqrt{\frac{1.44+2.56}{4}}=1
$$

The second feature still has magnitude $1.6$. An RMS of one is a property of the whole row. Individual features can exceed one.

## What happens when the input is ten times larger?

| Input | RMS | Normalized row with unit weights and zero epsilon |
|---|---:|---|
| $[3,-4,0,0]$ | $2.5$ | $[1.2,-1.6,0,0]$ |
| $[30,-40,0,0]$ | $25$ | $[1.2,-1.6,0,0]$ |

Multiplying a row by ten multiplies its squared values by 100. Taking the root brings the factor back to ten. The numerator and denominator grow together, so the factor cancels. Our example next layer now produces $2(1.2)-1.6=0.8$ for either row.

For any positive scale factor $c$, the same reasoning gives $\operatorname{RMS}(cx)=c\operatorname{RMS}(x)$. The cancellation is exact for a nonzero row with zero epsilon. With the small positive epsilon used in practice, it is approximate and becomes less accurate for rows near zero.

## The full formula

$$
y_i = \gamma_i \, \frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}}
$$

| Symbol | Meaning |
|---|---|
| $d$ | Number of features in one row, four in our example. |
| $x_i$ | The feature we are normalizing. The index $j$ runs through every feature when computing the sum. |
| $\epsilon$ | A small positive constant added before the square root. A value such as $10^{-5}$ keeps the denominator positive even for an all-zero row. |
| $\gamma_i$ | A learned multiplier for feature $i$. Each column has its own weight, shared across token rows. |
| $y_i$ | The final output for that feature. |

**Why learn a weight after normalizing?** The model may benefit from giving different features different strengths. With $\gamma=[2,0.5,1,1]$, the normalized row $[1.2,-1.6,0,0]$ becomes $[2.4,-0.8,0,0]$ in our simplified example. The row's RMS can change again after weighting.

**What about a row of zeros?** With positive epsilon the denominator becomes $\sqrt{\epsilon}$. Each numerator is still zero, so the output is zero.

**How does this differ from LayerNorm?** LayerNorm subtracts the row mean before scaling by the standard deviation with a safety term. RMSNorm uses the original feature values directly and divides by their root mean square with a safety term. For a constant row $[4,4,4,4]$, centering gives all zeros. RMSNorm gives approximately $[1,1,1,1]$ with unit weights.

## Checkpoint

Try $[1,-2,2,4]$ by hand. Use unit weights and ignore epsilon for this nonzero example. What is its RMS? Which entries stay negative after normalization? What changes if you double every input?

<details>
<summary>Reveal the calculation</summary>

The squares sum to $1+4+4+16=25$. The mean square is $25/4=6.25$, so the RMS is $2.5$. The normalized row is $[0.4,-0.8,0.8,1.6]$. Only the second feature is negative. Doubling the input doubles its RMS to $5$ and gives the same normalized row.

</details>

The idea to carry forward is that **every feature in a row needs the same denominator**. We calculate it from the entire row, then use it for each feature.

## Further reading

- Zhang and Sennrich introduced RMSNorm and studied the effect of removing the centering step. [Root Mean Square Layer Normalization, NeurIPS 2019](https://arxiv.org/abs/1910.07467)
- The reference definition shows where the stability term and learned weights appear. [PyTorch RMSNorm documentation](https://docs.pytorch.org/docs/main/generated/torch.nn.RMSNorm.html)
