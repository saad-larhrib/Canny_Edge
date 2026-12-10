# Manual Canny Edge Detector – Python Implementation

A complete implementation of the **Canny Edge Detection algorithm from scratch using Python and NumPy**, without relying on OpenCV's built-in image processing functions.

This project implements the main stages of the Canny edge detection pipeline manually, providing a better understanding of how edge detection works internally.

### Implemented Algorithms

1. **Grayscale Conversion:** Manual RGB-to-grayscale conversion using weighted intensity values.
2. **Gaussian Smoothing:** Generation of a 3×3 Gaussian kernel and manual convolution to reduce image noise.
3. **Gradient Calculation:** Sobel operators for calculating horizontal (Gx) and vertical (Gy) gradients.
4. **Gradient Magnitude and Direction:** Computation of edge strength and orientation.
5. **Non-Maximum Suppression (NMS):** Thinning detected edges by keeping local gradient maxima.
6. **Double Thresholding:** Classification of pixels into strong, weak, and non-edge pixels.
7. **Edge Tracking by Hysteresis:** Connecting weak edges to strong edges using 8-connectivity.

### Technologies
- Python
- NumPy
- Pillow (image loading and saving)

### Project Objectives
- Understand the mathematical foundations of the Canny algorithm.
- Implement image processing operations without OpenCV.
- Explore convolution, gradient computation, and edge detection.
- Establish a software reference implementation for a future hardware implementation using VHDL.

### Future Work
- Hardware implementation of the Canny algorithm using VHDL.
- FPGA-based image processing.
- Comparison between software and hardware implementations.
