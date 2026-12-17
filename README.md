# Four Pixels Away

**How far can I move an X before a neural network stops recognizing it?**

![The same noisy X centered, shifted two pixels right and shifted four pixels right](figures/cross.png)

*In this example, the background noise stays in place as the X moves to the right.*

I can look at all three images and tell you they're an X. So if a model gets every single image right when the X is in the middle, moving it a little to the right should be fine, right?

That was the part of this project that caught my attention. All three models reached 100% accuracy on centered images. Once I let the symbols move by up to four pixels, one of those scores dropped to **29%**.

This project grew out of what I learned about convolution and pooling in COMP 3360 at the University of Manitoba. The first part helped me understand what a filter picks up. The second made me question what I was actually measuring when I said my model was accurate.

In [Section 4](#4-why-did-that-corner-still-give-the-cnn-trouble), I also look at two research papers that gave me ideas for what to try next, from drawing a thicker X to changing how the CNN downsamples its feature maps.

[Read my original COMP 3360 report (PDF, 9 pages)](report.pdf)

The three figures here were made for this project. You'll find my original filter and pooling figures on page 1 of the report, the validation curves on page 5 and the test results on page 6.

<br>

## 1. What does a filter see?

I started with a vertical bar and a square. If I asked someone what those two shapes have in common, I doubt their first answer would be “the left side of both looks pretty much the same.” But that's exactly what made convolution click for me.

![A vertical bar and a square viewed through two edge filters, then ReLU and max pooling](figures/filters.png)

Look at the second column. The teal and orange lines are opposite responses from the **same filter**. As it moves across the bar, it goes from dark to light on one side and light to dark on the other. In a flat area, the positive and negative weights cancel out. A blur filter averages those pixels instead, which softens the edge.

In the last column, ReLU sets the negative responses to zero. Then max pooling keeps the strongest response in each 2 × 2 region. I can still see where the vertical edges are, but I've given up some precision about where they started. Move an edge within a pooling window and the maximum might stay the same. Move it across the boundary and a different window can light up.

I recreated this example with hand-picked filters on 20 × 20 images. In the report, I used 24 × 24 images. The CNN below learns its own filters during training.

<br>

## 2. Did the model learn the shape or where I put it?

I trained three classifiers to recognize a vertical line, a horizontal line, an X and a square outline in noisy 20 × 20 grayscale images.


- **MLP**  
  A multilayer perceptron reads the image as a list of 400 pixel values. A line one column over activates a different set of inputs.

- **CNN**  
  A convolutional neural network reuses each filter across the image. The same filter can pick up an edge in several places.

- **CNN with augmentation**  
  I kept the architecture and randomly moved each training image by up to two pixels along each axis.

For the original course experiment, I implemented the models and training and evaluation functions. The course provided the data generator, experiment settings and driver. Each test set contained 400 images. The two shifted sets sampled horizontal and vertical offsets independently, so “up to four” includes smaller moves too.

<br>

### Results from my original report

| Model | Trainable parameters | Centered | Up to 2 px | Up to 4 px |
| --- | ---: | ---: | ---: | ---: |
| MLP | 38,884 | 100% | 42.5% | 29% |
| CNN | 2,836 | 100% | 100% | 99% |
| CNN with augmentation | 2,836 | 100% | 100% | 100% |

The MLP was actually the first to reach 100% on the centered validation set. If I'd stopped there, I would've picked the model that missed **284 out of 400** images on the hardest test.

The CNN used 92.7% fewer parameters. A big reason is that the MLP connects every pixel to 96 hidden units, while the CNN reuses small filters. The extra training shifts helped the CNN get four more images right on the hardest set. That's a small gain next to the gap between architectures.

<br>

## 3. What did that last 100% hide?

One question was still bothering me. How many of those 400 images actually landed in the very top-right corner?

This follow-up tests all 81 positions individually. Each square below represents 400 predictions. The white outline marks the center. Moving one square to the right moves the symbol one pixel to the right. The noise stays in place.

![Accuracy by location. The MLP performs best near the center. Both CNNs handle more positions, with errors near the borders.](figures/positions.png)

Try following the middle row of the MLP plot. In this run, moving **one pixel right** took accuracy from 100% to 75%. Moving **two pixels right** took it to 25%.

The augmented CNN got every example right at 78 of the 81 positions. Four pixels up and four pixels right, it got **317 of 400** right. I'd be curious to see whether that same corner causes trouble after training with a different seed.

This is a **separate run** using a new implementation and a different sampling method. The first table summarizes randomly shifted examples from my report. The heatmaps give every position equal weight and reuse the same 400 backgrounds. The 32,400 predictions per model aren't independent examples. One run on four synthetic shapes also leaves open how well this carries over to photographs.

<br>

## 4. Why did that corner still give the CNN trouble?

To better understand what I was seeing, I brought in two papers on how CNNs respond when an image shifts. What I found interesting was that they gave me two different things to try with the same X.

**What if I changed the way I drew the X?**

In [*Why do deep convolutional networks generalize so poorly to small image transformations?*](https://arxiv.org/abs/1805.12177), Aharon Azulay and Yair Weiss found that the benefits of training on shifted images can depend on how closely the images resemble the training examples.

That got me thinking about how I generated my data. Every X has the same thickness and the same two diagonals. I moved it around and added noise, but what happens if someone draws a thicker X? I'd like to run the same 81-position test with a few different stroke widths and see how much of that accuracy holds up.

**What if I changed how the CNN shrinks the image?**

Richard Zhang's [*Making Convolutional Networks Shift-Invariant Again*](https://proceedings.mlr.press/v97/zhang19a.html) goes back to something I noticed in the first experiment. Moving an edge by one pixel can put it in a different pooling window. Zhang showed that smoothing the feature maps before downsampling can make predictions more consistent across shifts.

I'd try that with my two pooling layers and compare the heatmaps using the same training data and random seed. I'd look at the other 80 positions too. If the worst spot just moved to a different corner, I'd want to know.

<br>

## My Main Takeaway

I used to think of the validation set as the place where I checked whether the model worked. In this case, I could've kept adding centered images and still missed the thing I cared about.

It reminds me of working with a robot camera. I can line the robot up perfectly for a demo, but the moment someone else takes the controller, the object I care about might be halfway out of frame. That's the test I'd want to see before calling the model reliable.

<br>

## Run and Simulate

Use Python 3.12 in a virtual environment. The scripts generate the images locally and run on CPU. No dataset download is needed.

```bash
python -m pip install -r requirements.txt
python -m unittest
python experiment.py
python figures.py --source runs --out runs/figures
```

For a quick check, add `--epochs 1` to the training command. To try a different initialization and dataset, use `--seed 42`. Run `python figures.py` alone to redraw the figures from the saved results.

<br>

<details>
<summary>Model details and experiment files</summary>

Both networks use Adam with a learning rate of 0.01, cross-entropy loss, batches of 64 and 80 epochs. The follow-up uses 880 training images, 280 centered validation images and 400 test backgrounds. Gaussian noise has a standard deviation of 0.18 before clipping to [0, 1].

The CNN uses two 3 × 3 convolutions with padding 1, first 12 channels and then 24. Each is followed by ReLU and 2 × 2 max pooling. Spatial dimensions go from 20 × 20 to 10 × 10 to 5 × 5. Global average pooling gives the final classifier 24 values. The MLP uses one hidden layer with 96 units and ReLU.

- [Training and position sweep](experiment.py)
- [Filter demonstration and plots](figures.py)
- [Accuracy for every position](results/positions.csv)
- [Centered validation history](results/validation.csv)
- [Run settings](results/settings.txt)

The follow-up code and illustrations were created with AI assistance for this project. The course handout and starter files are excluded.

</details>
