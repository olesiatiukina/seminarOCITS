import torchvision
from torchvision.datasets import VOCSegmentation
import matplotlib.pyplot as plt

dataset = VOCSegmentation(
    root="./data",
    year="2012",
    image_set="train",
    download=True
)

img, mask = dataset[0]

plt.subplot(1,2,1)
plt.title("Image")
plt.imshow(img)

plt.subplot(1,2,2)
plt.title("Mask")
plt.imshow(mask)

plt.show()