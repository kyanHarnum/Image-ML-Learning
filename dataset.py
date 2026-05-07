import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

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
#Home computer dataset file path: r"D:\ML Practice\140k-real-and-fake-faces\real_vs_fake\real-vs-fake\train"
#School computer dataset file path: r"C:\Users\Rjkna\ML Practice\140k-real-and-fake-faces\real_vs_fake\real-vs-fake\train"


dataset_train = pd.read_csv(r"C:\Users\Rjkna\ML Practice\140k-real-and-fake-faces\train.csv")
dataset_test = pd.read_csv(r"C:\Users\Rjkna\ML Practice\140k-real-and-fake-faces\test.csv")

x_train = dataset_train["path"].to_numpy() #gets the path column from the dataset, so we can match the image to the label and train our model
y_train = dataset_train["label"].to_numpy() #gets the label column from the dataset, so we can match the image to the label and train our model

x_test = dataset_test["path"].to_numpy() #gets the path column from the dataset, so we can match the image to the label and train our model
y_test = dataset_test["label"].to_numpy() #gets the label column from the dataset, so we can match the image to the label and train our model

class faceDataset(Dataset):
    def __init__(self, paths, labels, img_dir,transform=None):
        self.paths = paths 
        self.labels = labels
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.paths) #returns the length of the dataset, so we can loop through it

    def __getitem__(self, idx): #gets the item at the specified index, which allows us to access the images and labels in a structured way
        img_path = os.path.join(self.img_dir, self.paths[idx]) #gets the path of the image from the dataset
        image = Image.open(img_path).convert('RGB') #opens the image using PIL
        label = int(self.labels[idx]) #gets the label of the image from the dataset

        if self.transform:
            image = self.transform(image) #applies the transformations to the image

        return image, label

training_transforms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(), #makes the image (c,h,w), a channel is RGB
    transforms.Normalize( #normalizes the image using the mean and std of the dataset, which allows us to have consistent data and improve the performance of the model
        mean = [0.5210, 0.4261, 0.3808],
        std = [0.2774, 0.2519, 0.2529]
    )
])

img_dir = r"C:\Users\Rjkna\ML Practice\140k-real-and-fake-faces\real_vs_fake\real-vs-fake"

train_dataset = faceDataset(paths=x_train, labels=y_train, img_dir=img_dir, transform=training_transforms)#creates a dataset object for the training dataset, which allows us to access the images and labels in a structured way, and apply the transformations to the images
test_dataset = faceDataset(paths=x_test, labels=y_test, img_dir=img_dir, transform=training_transforms)#creates a dataset object for the test dataset, which allows us to access the images and labels in a structured way, and apply the transformations to the images

train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True) #creates a dataloader for the training dataset, which allows us to loop through the dataset in batches and shuffle the data for better training
test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=False) #creates a dataloader for the test dataset, which allows us to loop through the dataset in batches and shuffle the data for better training

model = models.efficientnet_b0(weights="IMAGENET1K_V1") #loads the efficientnet_b0 model with pretrained weights from imagenet, which allows us to use the model for transfer learning and fine-tuning
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1) #replaces the last layer of the model with a new linear layer that has 1 output, which allows us to use the model for binary classification

device = torch.device("cuda" if torch.cuda.is_available() else "cpu") #checks if a GPU is available and sets the device accordingly, which allows us to use the GPU for faster training if available
model = model.to(device) #moves the model to the device, which allows us to use the GPU for faster training if available

criterion = nn.BCEWithLogitsLoss() #defines the loss function for binary classification, which combines a sigmoid layer and the binary cross-entropy loss in one single class
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001) #defines the optimizer for training the model, which updates the model parameters based on the computed gradients and the learning rate

for epoch in range(3): #loops through the number of epochs for training the model   
    model.train() #sets the model to training mode, which allows us to compute the gradients and update the model parameters
    for images, labels in train_dataloader: #loops through the training dataloader in batches
        images = images.to(device) #moves the images to the device, which allows us to use the GPU for faster training if available
        labels = labels.float().unsqueeze(1).to(device) #moves the labels to the device, converts them to float, and adds an extra dimension for compatibility with the loss function

        optimizer.zero_grad() #resets the gradients of the model parameters to zero, which allows us to compute the gradients for the current batch
        outputs = model(images) #passes the images through the model to get the outputs, which are the predicted probabilities for each class
        loss = criterion(outputs, labels) #computes the loss between the predicted outputs and the true labels, which measures how well the model is performing
        loss.backward() #computes the gradients of the loss with respect to the model parameters, which allows us to update the model parameters based on the computed gradients
        optimizer.step() #updates the model parameters based on the computed gradients and the learning rate, which allows us to improve the model's performance over time

        running_loss = loss.item() #gets the value of the loss for the current batch, which allows us to track the training progress
    print(f"Epoch {epoch+1} - Loss: {running_loss / len(train_dataloader):.4f}") #prints the average loss for the epoch, which allows us to monitor the training progress and see how well the model is learning