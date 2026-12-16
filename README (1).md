# Physics-Informed Neural Network for a Cantilever Beam

**Connecting artificial intelligence with classical mechanics through physics-informed learning.**

This project develops a Physics-Informed Neural Network (PINN) to predict the deflection, maximum bending stress and maximum transverse shear stress of a cantilever beam subjected to a concentrated point load at its free end. The implementation uses Python, PyTorch and Google Colab, and includes an interactive dashboard that compares predictions from the trained network with analytical solutions.

## 1. Motivation: Why combine AI and mechanics?

Imagine a diving board fixed at one end. When someone stands at its free end, the board bends. Increasing the load increases the deflection; increasing the thickness or material stiffness reduces it. These relationships are governed by mechanics rather than by arbitrary patterns in data.

Conventional neural networks generally learn relationships by minimizing differences between predicted and observed values. A Physics-Informed Neural Network additionally penalizes predictions that violate known physical equations and boundary conditions. In other words, the network learns from both data and the mathematical description of the physical system.

Mechanics and AI are therefore not as far apart as they may initially appear. Mechanics describes the behaviour of a system through mathematical equations, while a neural network provides a flexible mathematical representation of a solution. Automatic differentiation connects these two by allowing derivatives of the network output to be evaluated and incorporated into training.

For the simple beam considered here, classical mechanics already provides an analytical solution. The purpose of using a PINN is not to replace that inexpensive solution or claim superior accuracy. Instead, the analytical solution provides a transparent benchmark for understanding, implementing and verifying physics-informed learning before considering problems where analytical solutions may be difficult to obtain.

## 2. Problem description

A straight, uniform rectangular beam is fixed at its left end and subjected to a downward point load at its right end.

```text
 Fixed support                             Point load P
       |                                         ↓
       |=========================================●
       |                                         Free end
      x = 0                                     x = L
       |<------------- Length L ---------------->|
```

The model assumes a slender, prismatic beam, linear elastic material, constant Young's modulus and cross-section along each beam, and small deflections, consistent with Euler–Bernoulli beam theory. The load is static and positive in magnitude. The predicted stresses are beam-theory quantities, not local three-dimensional stresses near the support or load application point.

### Inputs and outputs

| Input | Symbol | Unit | Meaning |
|---|---|---|---|
| Beam length | $L$ | m | Distance from support to free end |
| Cross-sectional width | $b$ | m | Width of the rectangular section |
| Cross-sectional height | $h$ | m | Section depth in the bending direction |
| Young's modulus | $E$ | Pa | Material stiffness |
| Applied point load | $P$ | N | Downward force at the free end |

The three engineering outputs are maximum deflection (m), maximum bending stress (Pa), and maximum transverse shear stress (Pa). The dashboard converts these to mm and MPa for easier interpretation.

## 3. Mathematics of the cantilever beam

### 3.1 Cross-sectional properties

For a rectangular cross-section, the area $A$ and second moment of area $I$ are

$$
A=bh,\qquad I=\frac{bh^3}{12}.
$$

The product $EI$ is called flexural rigidity. It measures the resistance of the beam to bending. Notice that the height appears cubed in $I$: increasing the section depth can significantly reduce deflection.

### 3.2 Analytical solution

Let $w(x)$ denote downward deflection at position $x$ along the beam. The analytical deflection field is

$$
w(x)=\frac{Px^2(3L-x)}{6EI}.
$$

At the free end, $x=L$, the deflection is maximum:

$$
\delta_{\max}=\frac{PL^3}{3EI}.
$$

The magnitude of bending stress at the outer fibre of each cross-section is

$$
\sigma(x)=\frac{P(L-x)h}{2I}.
$$

Its maximum occurs at the fixed end:

$$
\sigma_{\max}=\frac{PLh}{2I}.
$$

The maximum transverse shear stress across a rectangular section occurs at its neutral axis. Since the internal shear force has constant magnitude $P$ along this beam, the cross-sectional maximum is

$$
\tau_{\max}=\frac{3P}{2A}.
$$

This does not mean shear stress is uniform through the section depth. It means that the maximum across each section is constant along the beam in the adopted theory.

### 3.3 Governing differential equation

Euler–Bernoulli beam theory relates deflection to transverse distributed loading. With downward deflection taken as positive, and no distributed load in the beam interior,

$$
EI\frac{d^4w}{dx^4}=0,\qquad 0<x<L.
$$

Why does the equation equal zero even though a force is applied? The point load acts at the boundary, not throughout the interior. Its effect enters through the free-end shear boundary condition.

The derivatives have physical meanings:

| Derivative | Interpretation |
|---|---|
| $w$ | Vertical deflection |
| $w'$ | Slope (approximately the rotation for small deflections) |
| $w''$ | Approximate curvature, related to bending moment |
| $w'''$ | Related to internal shear force |
| $w''''$ | Related to distributed loading for constant $EI$ |

### 3.4 Boundary conditions

The governing equation alone does not uniquely specify the beam response. Four boundary conditions describe how the beam is supported and loaded.

| Location | Physical meaning | Mathematical condition |
|---|---|---|
| Fixed end | No displacement | $w(0)=0$ |
| Fixed end | No rotation | $w'(0)=0$ |
| Free end | No applied bending moment | $EIw''(L)=0$ |
| Free end | Applied downward point load | $EIw'''(L)=-P$ |

The negative sign follows the adopted downward-positive deflection convention. Together, the governing equation and these four conditions yield the analytical deflection field given above.

## 4. How the PINN connects AI with mechanics

### 4.1 What does the neural network learn?

Instead of predicting three unrelated numbers, the neural network approximates a single deflection field. Deflection, bending stress and shear stress are then obtained from the same field and its derivatives. This provides a direct mathematical connection between the outputs.

The network takes six inputs: spatial position and five beam parameters. Its architecture is

```text
Normalized position + five standardized beam parameters
                         ↓
              Fully connected layer (64)
                         ↓
              Fully connected layer (64)
                         ↓
              Fully connected layer (64)
                         ↓
              Fully connected layer (64)
                         ↓
                Dimensionless deflection
                         ↓
              Automatic differentiation
                         ↓
       Deflection | Bending stress | Shear stress
```

The hidden layers use the `Tanh` activation function, which is smooth and supports the higher-order derivatives required by the beam equation. The implementation uses double precision (`float64`).

### 4.2 Why normalize the physical equations?

The input quantities have very different magnitudes: Young's modulus can be around $10^{11}$ Pa, while deflection may be a fraction of a millimetre. Directly combining dimensional residuals can make optimization poorly scaled.

Define dimensionless position and deflection as

$$
\xi=\frac{x}{L},\qquad u=\frac{EI}{PL^3}w.
$$

Thus $\xi$ varies from zero to one, regardless of beam length, and the physical deflection is recovered using

$$
w(x)=\frac{PL^3}{EI}u(\xi).
$$

Using the chain rule, $d/dx=(1/L)d/d\xi$. Substitution gives the dimensionless governing equation and boundary conditions:

$$
u''''(\xi)=0,
$$

$$
u(0)=0,\quad u'(0)=0,\quad u''(1)=0,\quad u'''(1)=-1.
$$

Hereafter primes denote differentiation with respect to $\xi$. The five beam parameters supplied to the network are also standardized using the training-set means and standard deviations.

### 4.3 Recovering engineering outputs from the network

Let $\hat u$ denote the predicted dimensionless deflection. The output quantities are reconstructed as

$$
\hat\delta_{\max}=\frac{PL^3}{EI}\hat u(1),
$$

$$
\hat\sigma_{\max}=\frac{PLh}{2I}|\hat u''(0)|,
$$

$$
\hat\tau_{\max}=\frac{3P}{2A}|\hat u'''(0)|.
$$

These expressions evaluate the network at the locations of the theoretical maxima. An approximate network can have unexpected extrema elsewhere, so the training implementation also checks its predicted spatial profiles on a discrete grid.

### 4.4 Automatic differentiation

PyTorch's `torch.autograd.grad()` computes derivatives of the neural network output with respect to the spatial coordinate. Applying it repeatedly produces the first, second, third and fourth derivatives without finite-difference approximations.

The second derivative is used to obtain bending stress, the third derivative to obtain shear stress, and the fourth derivative to evaluate the governing equation. The network parameters remain trainable through these derivative calculations.

## 5. How the model learns: the loss function

The model is trained by minimizing a combination of three losses:

$$
\mathcal{L}_{\mathrm{total}}=\lambda_d\mathcal{L}_{\mathrm{data}}+\lambda_p\mathcal{L}_{\mathrm{physics}}+\lambda_b\mathcal{L}_{\mathrm{BC}}.
$$

The three weights are initially set to one in this implementation.

### 5.1 Data loss: match the known answers

Each analytically generated beam configuration provides three reference outputs. They are converted to dimensionless targets:

$$
y_{1i}=\frac{E_iI_i\delta_i}{P_iL_i^3},\quad y_{2i}=\frac{2I_i\sigma_i}{P_iL_ih_i},\quad y_{3i}=\frac{2A_i\tau_i}{3P_i}.
$$

For a batch of $N_d$ beam configurations, the data loss is

$$
\mathcal{L}_{\mathrm{data}}=\frac{1}{N_d}\sum_{i=1}^{N_d}\left[(\hat u_i(1)-y_{1i})^2+(|\hat u_i''(0)|-y_{2i})^2+(|\hat u_i'''(0)|-y_{3i})^2\right].
$$

Simply put, the network is penalized when its predicted engineering outputs differ from the reference data.

### 5.2 Physics loss: obey the governing equation

At $N_f$ interior spatial points (called collocation points), the model evaluates its fourth spatial derivative:

$$
\mathcal{L}_{\mathrm{physics}}=\frac{1}{N_f}\sum_{j=1}^{N_f}[\hat u_j''''(\xi_j)]^2.
$$

No additional measured deflection values are needed at these points. The physical equation itself supplies the training constraint: the fourth derivative should be zero.

### 5.3 Boundary loss: respect the support and loading

For $N_b$ beam configurations, the boundary loss is

$$
\mathcal{L}_{\mathrm{BC}}=\frac{1}{N_b}\sum_{i=1}^{N_b}\left[\hat u_i(0)^2+\hat u_i'(0)^2+\hat u_i''(1)^2+(\hat u_i'''(1)+1)^2\right].
$$

This penalizes movement or rotation at the fixed support, nonzero bending moment at the free end, and inconsistency with the applied end load.

During training, the optimizer adjusts the network weights to reduce all three losses. Physics and boundary conditions are enforced through penalties (soft constraints), so small residuals must be checked rather than assuming that training guarantees exact physical compliance.

## 6. Dataset and training

The first code block generates 5,000 synthetic beam configurations using the analytical equations. These are not experimental measurements.

| Parameter | Sampling range |
|---|---|
| Length | 1–5 m |
| Width | 0.05–0.20 m |
| Height | 0.05–0.25 m |
| Young's modulus | 70–210 GPa |
| Point load | 100–10,000 N |

Configurations are retained only when $L/h\geq10$, $\delta_{\max}/L\leq0.02$, and $\sigma_{\max}\leq100$ MPa. These are selected screening criteria, not universal engineering safety limits. Rejection sampling means the retained configurations do not necessarily have independent or uniform marginal distributions.

| Training setting | Configuration |
|---|---|
| Training / validation / test | 3,500 / 750 / 750 |
| Hidden layers | 4 layers, 64 neurons each |
| Activation | Tanh |
| Precision | Float64 |
| Adam epochs | 500 |
| Initial learning rate | 0.001 |
| Batch size | 128 |
| Interior collocation points | 3 per beam per training epoch |
| L-BFGS refinement | Up to 500 iterations on 512 training configurations |
| Model selection | Validation loss |
| Random seed | 42 |

Adam performs initial optimization; L-BFGS subsequently refines the solution using a fixed subset and fixed collocation points. The refinement is retained only if validation loss improves.

## 7. Understanding the notebook

| Code block | Purpose | Main implementation |
|---|---|---|
| 1 | Generate analytical dataset | NumPy, pandas, beam equations, screening and CSV export |
| 2 | Train and evaluate PINN | `BeamPINN`, `derivative()`, `calculate_loss()`, Adam, L-BFGS, `predict_beam_outputs()` |
| 3 | Interactive demonstration | ipywidgets, Plotly, live PINN inference and analytical comparison |
| Optional evaluation cell | Present held-out performance | Test metrics, parity plots and relative errors |

The dashboard lets users change beam dimensions, material stiffness and load, compare three predicted quantities against analytical values, visualize the original and deformed beam, and inspect spatial deflection and stress profiles. Deformation magnification is for visualization only; the numerical outputs retain their physical units.

## 8. Example: a simple beam

Consider a beam with length 2 m, width 100 mm, height 150 mm, Young's modulus 200 GPa and an end load of 1,000 N.

| Quantity | Analytical reference |
|---|---:|
| Maximum deflection | 0.474074 mm |
| Maximum bending stress | 5.333333 MPa |
| Maximum transverse shear stress | 0.100000 MPa |

The dashboard obtains the corresponding PINN predictions from the trained model and calculates the percentage difference independently. The values above are analytical benchmarks, not reported neural-network results.

Try these experiments in the interactive dashboard:

| Change from baseline | Expected deflection | Expected bending stress | Expected shear stress |
|---|---:|---:|---:|
| Double the load | 2 times | 2 times | Unchanged |
| Double the length | 8 times | 2 times | Unchanged |
| Reduce modulus from 200 to 70 GPa | 2.857 times | Unchanged | Unchanged |
| Halve the section height | 8 times | 4 times | 2 times |

Each experiment changes one parameter while holding the others constant. These are consequences of the analytical equations and provide intuitive checks of the complete prediction pipeline.

## 9. Evaluating prediction accuracy

The model is assessed using held-out beam configurations, with mean absolute error (MAE), root mean squared error (RMSE), coefficient of determination ($R^2$), mean absolute percentage error (MAPE), percentile errors and physics residuals.

For a positive analytical reference value $y$ and prediction $\hat y$, the absolute relative error is

$$
\text{Relative error (\%)}=100\frac{|y-\hat y|}{|y|}.
$$

A parity plot places the analytical value on the horizontal axis and the PINN prediction on the vertical axis. Predictions close to the diagonal line indicate agreement. The dashboard also compares spatial profiles, while the training code checks governing-equation and boundary-condition residuals. Numerical results should be read from the actual executed notebook or its exported metrics, rather than inferred from the model architecture.

<!-- Optional: Add an actual dashboard screenshot here after uploading it to the repository.
![Interactive PINN dashboard](images/dashboard.png)
-->

## 10. Running the project in Google Colab

1. Download or open the repository's Jupyter notebook (`.ipynb`) in [Google Colab](https://colab.research.google.com/).
2. Install dependencies if needed:

   ```python
   !pip -q install numpy pandas torch scikit-learn matplotlib ipywidgets plotly
   ```

3. Execute Block 1 to generate the dataset.
4. Execute Block 2 to train, validate and test the network.
5. Execute the widget setup and Block 3 in the same active runtime.
6. Select a predefined beam scenario or change the input sliders, then click **Run Simulation**.
7. Optionally run the held-out test-set visualization cell.

The interactive dashboard uses Python callbacks and is intended to run in Colab. GitHub's static notebook preview does not execute these callbacks. The trained model and generated files should be downloaded or stored persistently before ending the Colab session. Restoring a checkpoint in a fresh runtime also requires reconstructing the network and inference functions; the dashboard as written expects these to be available from Block 2.

## 11. Generated files

The implementation exports the analytical dataset (`cantilever_beam_dataset.csv`) and the following principal results inside `PINN_Results/`:

| File | Contents |
|---|---|
| `beam_pinn_model.pth` | Trained weights, normalization and architecture settings |
| `PINN_test_metrics.csv` | Held-out prediction metrics |
| `PINN_test_predictions.csv` | Analytical and predicted outputs for test beams |
| `PINN_training_history.csv` | Adam training and validation losses |
| `PINN_physics_verification.csv` | Physics and boundary residuals and spatial checks |
| `New_Beam_Prediction.csv` | Comparison for an example configuration |
| `Beam_Deflection_Profile.csv` | Analytical and predicted deflection along the example beam |
| PNG and SVG plots | Training convergence, parity plots and deflection profile |

The interactive dashboard additionally writes `Current_Beam_Simulation.csv` and `Current_Beam_Profiles.csv` for the selected configuration.

## 12. Scope and limitations

An important feature of this benchmark is that the exact dimensionless solution is

$$
u(\xi)=\frac{\xi^2(3-\xi)}{6}.
$$

It is independent of the five physical parameters. Accordingly, the dimensionless supervised targets are always $(1/3,1,1)$. Much of the variation in physical outputs is already captured by analytical scaling. The 5,000 configurations therefore do not represent 5,000 independent dimensionless solution shapes.

This project demonstrates the implementation and numerical verification of a data-assisted PINN, not a demonstrated advantage over analytical formulas, experimental validation, or learning of complex parametric physics. Its scope is restricted to a uniform rectangular cantilever beam with a static free-end point load and the stated beam-theory assumptions. The model should not be used as a certified structural design or safety assessment tool.

## 13. Key takeaway

Artificial intelligence and mechanics can be connected through a shared mathematical representation of physical behaviour. A neural network approximates a displacement field, automatic differentiation connects that field to mechanical quantities, and the loss function incorporates the physical laws and boundary conditions that describe the system. The cantilever beam provides a simple, interpretable setting in which every step of this connection can be examined against a known analytical solution.
