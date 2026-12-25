# Fused RMSNorm + Residual CUDA Kernel

This project explores how a Transformer normalizes one token’s features and how a GPU can combine that operation with a residual addition.

## Start with the math

**[Lesson 1 · Understanding RMSNorm](docs/01-rmsnorm.md)**

Why do the rows **[3, −4, 0, 0]** and **[30, −40, 0, 0]** produce almost the same normalized values? Follow the calculation by hand, check the result, and see where the learned weights enter.

## Learning path

| Stage | Question to answer |
|---|---|
| 1 · RMSNorm | How can one number describe the scale of a row? |
| 2 · Residual connections | Which two rows are added, and why does the order matter? |
| 3 · GPU execution | How can many threads cooperate to compute one sum of squares? |
| 4 · Fusion and measurement | What work can one kernel share, and how do we check correctness and measure speed? |

The current lesson covers stage 1. The checkpoint is to explain the formula and normalize a new row by hand.
