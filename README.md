# Cellular Diagnosis - Leveraging AI for Malaria Detection 

**Abstract**

Malaria remains a significant public health concern, particularly in regions where it is endemic. Timely and accurate diagnosis is crucial for effective treatment and control of the disease. In this study, we propose a deep learning-based approach for malaria diagnosis using thin blood smear slide images of segmented cells. These images are captured from slides prepared using the thin blood smear technique, focusing on individual blood cells, especially red blood cells, and any malaria parasites present within them. Our objective is to build an image classifier that can accurately predict whether a cell is infected with malaria based on these images. The proposed classifier aims to provide a rapid and reliable diagnostic tool that can assist healthcare professionals in identifying malaria-infected cells efficiently. The development of such a classifier has the potential to improve diagnostic accuracy, streamline healthcare processes, and contribute to the effective management of malaria. I have tried custom CNN model and pretrained ResNet50, InceptionV3 architectures for building image cell classification and achieved 0.961, 0.966 and 0.974 test accuracies respectively. 

**Dataset**

The dataset contains 27,558 cell images and its corresponding labels. The dataset is balanced with half of the images depicting cells infected with malaria parasites [parasitized cells] and the other half showing uninfected cell. All the images are of PNG format. 
Size of the dataset is 337 MB. 

*https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html*

**Exploratory Data Analysis**

It is important to understand the distribution of class labels to check for the class imbalance. Imbalanced datasets can lead to models that are biased towards majority class. This can result in poor performance on the minority class. The selection of performance metric is also driven by the class imbalance. 

The following bar chart in Fig 1 shows the distribution of cell labels in the given dataset. It can be observed that there are equal number of images for both the Parasitized and Uninfected classes. Therefore, the dataset is said to be balanced dataset. 

<img width="977" height="449" alt="image" src="https://github.com/user-attachments/assets/cb86ff87-1436-4811-90f5-f6faf7d9d58f" />

                                  Fig 1 – Bar chart showing distribution of class labels.

The following Fig 2 shows few sample images from the dataset to give the understanding of the dataset.

<img width="977" height="166" alt="image" src="https://github.com/user-attachments/assets/ef0f1353-9030-4189-bbab-06bff1ba8f2a" />

                                  Fig 2 – Sample images from the dataset

Pixel intensities represent the grayscale or color values at each point in an image, and understanding their distribution and properties can significantly impact the effectiveness of various algorithms and applications. The following summary statistics computed from the pixel values offer valuable insights into various aspects of the image dataset.
* Mean Pixel Value – 116.997
* Median Pixel Value – 161.0
* Standard Deviation of Pixel Value – 73.546

  * Mean Pixel Value (116.997) - The mean pixel value is the average intensity of all the pixels in the image. It indicates the overall brightness of the image. A higher mean suggests a brighter image, while a lower mean indicates a darker image. The mean provides a measure of the central tendency of pixel intensities. For a grayscale image, it ranges from 0 (black) to 255 (white).
  * Median Pixel Value (161.0) - The median pixel value is the middle value of the pixel intensities when they are sorted in ascending order. The median is another measure of central tendency that is less sensitive to outliers than the mean. It represents the middle point of the pixel intensity distribution. Comparing the median with the mean can provide insights into the skewness of the distribution. If the mean is significantly lower than the median, the distribution may be left-skewed (more dark pixels). If the mean is higher than the median, the distribution may be right-skewed (more bright pixels).
  * Standard Deviation of Pixel Values (73.546) - The standard deviation measures the spread or dispersion of pixel values from the mean. A higher standard deviation indicates higher contrast in the image, with pixel values spread out over a wider range. A lower standard deviation indicates lower contrast, with pixel values clustered close to the mean. It quantifies the variation in pixel intensities. Images with a lot of texture or detail will typically have a higher standard deviation compared to smooth or uniform images.
  
The mean and standard deviation together provide a sense of the overall brightness and contrast of the image. For example, an image with a mean close to 127 (mid-gray) and a high standard deviation will have good contrast, with both dark and light regions. Comparing the mean and median can reveal the skewness of the intensity distribution. If the mean and median are close, the distribution is likely symmetrical. Significant differences suggest skewness, which can indicate the presence of shadows or highlights dominating the image. These statistics can also indicate image quality issues. For example, a very low standard deviation might suggest a lack of detail or over-smoothing, while a high standard deviation might suggest high noise levels.
The mean pixel value of 116.997 is slightly below mid-gray, indicating that the image is generally darker. The median pixel value of 161.0, which is higher than the mean, suggests a right-skewed distribution with more brighter pixels. The standard deviation of 73.546 indicates a reasonably high level of contrast and variation in pixel intensities. Together, these statistics suggest that the image contains predominantly dark areas but also has bright regions that raise the median value. The high standard deviation reflects a good range of intensities, contributing to a rich contrast within the image.

Also, it is important to understand the heights and widths of the images in the dataset. This can be done by plotting histograms of image heights and image widths. It can be observed from the Fig 3 that all the image heights and widths fall in the range of 100-150.

The data has been split into train and test in the ratio of 75:25 respectively by maintaining the same class label distribution. Then the image data has been featurized using Image Data Generator in python. While doing this, image data has been augmented applying various transformations to the existing data. By exposing the model to varied versions of the training data, augmentation helps prevent overfitting, where the model performs well on training data but poorly on unseen data. The model learns to generalize better to new, unseen data, as it has been trained on diverse and varied examples. The array data has been scaled between 0 and 1 for faster convergence. 

The following are the augmentations applied on the train data. 


<img width="977" height="389" alt="image" src="https://github.com/user-attachments/assets/b6f8a4d4-d6df-4d5f-99d4-8ae2f51ca5d9" />

                                    Fig 3 – Histogram of image heights and widths

| Augmentation Parameter	| Range |
| -----------------------|-------|
| Rotation	              | 20    | 
| Brightness	            | 0.5-1 | 
| Horizontal Flip	      | True  | 
| Zoom	                  | 0.2   |

     Fig 4 – Augmentation parameters table

**Literature Review**

Agus Eko Minarno et al [2023] [1] studied classification of malaria cell image using Inception-V3 architecture.  Malaria is a serious global health issue caused by infected mosquito bites, potentially leading to severe conditions or death if not diagnosed and treated early. This study focuses on classifying malaria cell images using the Inception-V3 architecture. The researchers trained the model on 27,558 malaria cell images and tested three different optimization scenarios. Scenario 1 used the SGD optimizer, achieving a loss value of 0.13 and an accuracy of 95%. Scenario 2 applied the Adam optimizer, resulting in a loss value of 0.09 and an accuracy of 96%. Scenario 3 implemented the RMSprop optimizer, which achieved the best performance with a loss value of 0.08 and an accuracy of 97%. The study concludes that the Inception-V3 model with the RMSprop optimizer provides the highest accuracy and lowest loss, effectively classifying malaria cells.

**Modelling**

The concept of transfer learning has been used for solving this problem. Transfer learning is a machine learning technique where a model developed for a particular task is reused as the starting point for a model on a second task. This is particularly effective in the context of Convolutional Neural Networks (CNNs) for image processing tasks. Using a pre-trained CNN architecture involves leveraging a model that has been previously trained on a large dataset, such as ImageNet, and then fine-tuning it for a new, related task. 

Before opting for transfer learning, a custom CNN architecture has been built using the convolution, Maxpooling and dense layers. This has been done to set a benchmark if the transfer learning can really improve the model performance compared to custom model.

All the models are trained using the following parameters.

<img width="712" height="172" alt="image" src="https://github.com/user-attachments/assets/9040eaad-eec6-4204-b577-ab856db0d7f3" />

The following Fig 5 is the architecture for custom model.

<img width="977" height="530" alt="image" src="https://github.com/user-attachments/assets/956fb9ed-978a-498b-a64c-1d4c74e130ae" />

                                        Fig 5 – Custom model CNN architecture

The model has 3.304 million parameters (of 12.61 MB size). The solution converged at 18th epoch with the following plots. 

<img width="977" height="386" alt="image" src="https://github.com/user-attachments/assets/028e2581-7cf7-442e-947a-5c554b50c292" />

                                        Fig 6 – Loss and accuracy plots for custom CNN model

The second model tried out is ResNet50. The model has 23.805 million parameters (of size 90.81 MB)

<img width="977" height="346" alt="image" src="https://github.com/user-attachments/assets/fe80b7e7-6c9d-45e5-bab3-0a4579828f3c" />

                                         Fig 7 – ResNet50 model architecture

Using this model, the solution converged at 7th epoch. The following plots are obtained after the convergence which is shown in the Fig 8.

The third model is InceptionV3 shown in the Fig 9. It has 22.039 million parameters. The solution converged at 15th epoch. The plots obtained at convergence are shown in the Fig 10.

<img width="977" height="388" alt="image" src="https://github.com/user-attachments/assets/c859e60d-0607-44a3-a257-8e4d05a786e4" />

                                         Fig 8 – Loss and accuracy plots for ResNet50 model                                       

<img width="977" height="347" alt="image" src="https://github.com/user-attachments/assets/c46ced27-98cf-4847-9471-10d281ed22b8" />

                                         Fig 9 – InceptionV3 model architecture

<img width="977" height="381" alt="image" src="https://github.com/user-attachments/assets/6df835fd-6e8d-4749-880c-d7dce496cff2" />

                                         Fig 10 – Loss and accuracy plots for InceptionV3 model

<img width="712" height="86" alt="image" src="https://github.com/user-attachments/assets/e987ccf8-278d-4e86-a662-2a18ccadf140" />
                                         
                                        Fig 11- Consolidated results

**Conclusion**

The results demonstrate the efficacy of using advanced convolutional neural network architectures for the classification of malaria cell images. The comparison between a Custom Model, ResNet50, and InceptionV3 reveals significant insights:

* Custom Model - The Custom Model achieved a train loss of 0.1385 and a test loss of 0.1186, with a train accuracy of 95.21% and a test accuracy of 96.14%. While the model performed well, its accuracy and loss values were not as optimal as the pre-trained models.

* ResNet50 - The ResNet50 model outperformed the Custom Model, achieving a train loss of 0.0933 and a test loss of 0.0949. It recorded a train accuracy of 96.76% and a test accuracy of 96.68%. This indicates that ResNet50's deeper architecture and pre-trained weights significantly improved performance.

* InceptionV3 - The InceptionV3 model delivered the best results, with a train loss of 0.0737 and a test loss of 0.0765. It achieved a train accuracy of 97.41% and a test accuracy of 97.46%. The superior performance of InceptionV3 can be attributed to its sophisticated architecture, which captures complex patterns and features more effectively.

The findings suggest that leveraging pre-trained CNN architectures, particularly InceptionV3, provides a robust solution for malaria detection in cell images. The high accuracy and low loss values indicate that these models can reliably assist in early detection, which is crucial for timely treatment and reducing mortality rates associated with malaria.

In conclusion, the project successfully demonstrates that AI, using advanced CNN models, holds significant promise for improving the diagnosis and treatment of malaria, potentially saving countless lives through early detection and intervention.

**Future Work**

The computation resources have been the major limitation to train the model using the complex architecture. This could be overcome by using the neural engine which can handle complex computations. This project could further be trained with ensemble models [models combined] to enhance the performance by combining the strengths of multiple models. 

Since the CNN trained model weights are of huge size, loading the weights might take some time and therefore, achieving low latency is the key issue here. Latency is the time taken for the prediction when request is sent through the model. So, these architectures can be fine tuned and optimized to achieve the low latency. 

**References**

1.	Minarno, A. E., Aripa, L., Azhar, Y., & Munarko, Y. (2023). Classification of malaria cell image using inception-v3 architecture. JOIV: International Journal on Informatics Visualization, 7(2), 273-278.
Link - *https://www.joiv.org/index.php/joiv/article/view/1301*

2.	Kumar, S., Vardhan, H., Priya, S., & Kumar, A. (2023). Malaria detection using deep convolution neural network. arXiv preprint arXiv:2303.03397.
Link - *https://arxiv.org/pdf/2303.03397*

3.	Liang, Z., Powell, A., Ersoy, I., Poostchi, M., Silamut, K., Palaniappan, K., ... & Thoma, G. (2016, December). CNN-based image analysis for malaria diagnosis. In 2016 IEEE international conference on bioinformatics and biomedicine (BIBM) (pp. 493-496). IEEE.
Link - *https://ieeexplore.ieee.org/document/7822567*

4.	Alnussairi, M. H. D., & Ibrahim, A. A. (2022). Malaria parasite detection using deep learning algorithms based on (CNNs) technique. Computers and Electrical Engineering, 103, 108316.
Link - *https://www.sciencedirect.com/science/article/abs/pii/S0045790622005389*

5.	Joshi, A. M., Das, A. K., & Dhal, S. (2020, November). Deep learning based approach for malaria detection in blood cell images. In 2020 IEEE region 10 conference (TENCON) (pp. 241-246). IEEE.
Link - *https://ieeexplore.ieee.org/document/9293753*
                                        
