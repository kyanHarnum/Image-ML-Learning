import torch
import os
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy
import cv2
from itertools import islice
import pandas as pd
import torchvision.transforms as transforms 


'''
Going to make our images into proccessable data, we're going to preproccess prep the images, by making the size 224x224, then creaqting the image structure into a tensor
a tensor is collecions of data in a structured type that are optimized by numbers to be ready for calculations. Tensors have a rank, shape, and dtype



rank: defines how many dimensions the tensor contains
shape: which defines the size of each dimension of the data
dtype: which defines the data type of the tensor

ex: rankType: “1” ------- has one dimension, flat dataset
Shape: Array(1) > 0:3
dataType: “float32”

so our dataset is one dimension, has a shape of 1, datatype float32

going to normalize our dataset so it becomes consistent and to eliminate redundance, improve accuracy and enable proccessing

Going to loop every image into the transforms compose method and break it into preproccessed data

want to create our own mean and std with our image sets

Tensors: ways to store input data, 3 input channels for every frame. Can be a single value

'''
dataset = r"D:\ML Practice\140k-real-and-fake-faces\real_vs_fake\real-vs-fake\train"


training_transforms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor() #makes the image (c,h,w), a channel is RGB
])

#fake faces dataset

train_dataset = torchvision.datasets.ImageFolder(root = dataset, transform = training_transforms)
train_loader = torch.utils.data.DataLoader(dataset = train_dataset, batch_size=32, shuffle=False)


#gets our overall mean and std for training
def get_mean_and_std(loader):
    mean = 0
    std = 0
    total_images = 0
    for images, _ in loader:
        batch_size = images.size(0) #gets total amount of images in our testing batch

        images = images.view(batch_size, images.size(1), -1) # transforms from (b,c,h,w) to (b,c,h*w)

        mean += images.mean(2).sum(0) #gets the mean of all pizels across all channels
        std += images.std(2).sum(0)

        total_images += batch_size
        print(total_images)

    mean /= total_images
    std /= total_images

    print("mean: ", mean)
    print("std: ", std)


    return mean, std

get_mean_and_std(train_loader)

# mean:  tensor([0.5210, 0.4261, 0.3808])
#std:  tensor([0.2468, 0.2215, 0.2189])
