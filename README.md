# EGT309_26S1_test


### Name: Gua Yihao
### Admin Number: 242851Z
### Github Link: https://github.com/g-yihao28a/EGT_309_Test

#### Q2(a): Documenting Your Python Class:
The python class used is called segmenter and have 3 main functions. 
Function __init__ is used to intialise the workflow. It selects the main device, processor and the AI model for storing

Function detect_features is used to identify the features in the image and make sure the image format is correct

Function create_mask is used to move a fixed kernel over the image to produce another image that helps with computer vision


#### Q2(d) Suggest Improvements to the Code:
Current improvements:
1. Added model evaluation.
2. Added variables "ymin, xmin, ymax, xmax" to make code easier to understand
3. Custom Padding is used to mitigate problems like negative indices and out of bound overflows

Suggested improvements:
1. Add support for both batch and stream processing to allow the code to be more versatile
2. Add GPU resource management for the model to prevent high vram consumption


#### Q4 Advanced Github features implemented:

Added a requirement.txt file for downloading required libraries
Added a CI testing github action

